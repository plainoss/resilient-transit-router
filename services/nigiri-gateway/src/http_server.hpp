#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

#include "json.hpp"

namespace rtr::gateway {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::string body;
};

struct HttpResponse {
  int status{200};
  std::string content_type{"application/json"};
  std::string body;
};

using HttpHandler = std::function<HttpResponse(HttpRequest const&)>;

inline std::string reason_phrase(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 500:
      return "Internal Server Error";
    case 503:
      return "Service Unavailable";
    default:
      return "OK";
  }
}

inline int hex_digit_value(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return 10 + (c - 'a');
  }
  if (c >= 'A' && c <= 'F') {
    return 10 + (c - 'A');
  }
  return -1;
}

inline std::string url_decode(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '+') {
      out.push_back(' ');
    } else if (s[i] == '%' && i + 2 < s.size()) {
      int const hi = hex_digit_value(s[i + 1]);
      int const lo = hex_digit_value(s[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
      } else {
        out.push_back(s[i]);
      }
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

inline std::unordered_map<std::string, std::string> parse_query_params(
    std::string_view query) {
  std::unordered_map<std::string, std::string> params;
  std::size_t pos = 0;
  while (pos < query.size()) {
    auto const amp = query.find('&', pos);
    auto const pair = query.substr(
        pos, amp == std::string_view::npos ? std::string_view::npos
                                           : amp - pos);
    if (!pair.empty()) {
      auto const eq = pair.find('=');
      if (eq == std::string_view::npos) {
        params[url_decode(pair)] = "";
      } else {
        params[url_decode(pair.substr(0, eq))] =
            url_decode(pair.substr(eq + 1));
      }
    }
    if (amp == std::string_view::npos) {
      break;
    }
    pos = amp + 1;
  }
  return params;
}

inline HttpRequest parse_http_request(std::string const& raw) {
  HttpRequest req;
  auto const header_end = raw.find("\r\n\r\n");
  std::string const head =
      header_end == std::string::npos ? raw : raw.substr(0, header_end);
  if (header_end != std::string::npos) {
    req.body = raw.substr(header_end + 4);
  }
  std::istringstream iss(head);
  std::string target;
  iss >> req.method >> target;
  auto const qpos = target.find('?');
  if (qpos == std::string::npos) {
    req.path = target;
  } else {
    req.path = target.substr(0, qpos);
    req.query = target.substr(qpos + 1);
  }
  return req;
}

inline std::string format_http_response(HttpResponse const& res) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << res.status << " " << reason_phrase(res.status) << "\r\n"
      << "Content-Type: " << res.content_type << "\r\n"
      << "Content-Length: " << res.body.size() << "\r\n"
      << "Connection: close\r\n"
      << "\r\n"
      << res.body;
  return oss.str();
}

inline std::string read_full_http_request(int fd) {
  timeval tv{};
  tv.tv_sec = 10;
  tv.tv_usec = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  std::string buf;
  buf.reserve(4096);
  char chunk[4096];
  std::size_t content_length = 0;
  std::size_t header_end = std::string::npos;

  while (buf.size() < 4 * 1024 * 1024) {
    auto const n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n <= 0) {
      break;
    }
    buf.append(chunk, static_cast<std::size_t>(n));
    if (header_end == std::string::npos) {
      header_end = buf.find("\r\n\r\n");
      if (header_end != std::string::npos) {
        std::istringstream hss(buf.substr(0, header_end));
        std::string line;
        while (std::getline(hss, line)) {
          if (!line.empty() && line.back() == '\r') {
            line.pop_back();
          }
          std::string lower = line;
          for (auto& ch : lower) {
            if (ch >= 'A' && ch <= 'Z') {
              ch = static_cast<char>(ch - 'A' + 'a');
            }
          }
          constexpr std::string_view kClPrefix = "content-length:";
          if (lower.rfind(kClPrefix, 0) == 0) {
            auto val = lower.substr(kClPrefix.size());
            auto const first = val.find_first_not_of(" \t");
            if (first != std::string::npos) {
              val = val.substr(first);
              if (!val.empty() && val[0] != '-') {
                try {
                  auto const parsed = std::stoll(val);
                  if (parsed >= 0) {
                    content_length = static_cast<std::size_t>(parsed);
                  }
                } catch (...) {
                  content_length = 0;
                }
              }
            }
            break;
          }
        }
      }
    }
    if (header_end != std::string::npos &&
        buf.size() >= header_end + 4 + content_length) {
      break;
    }
  }
  return buf;
}

inline void send_all(int fd, std::string const& data) {
#ifdef MSG_NOSIGNAL
  constexpr int kSendFlags = MSG_NOSIGNAL;
#else
  constexpr int kSendFlags = 0;
#endif
  std::size_t sent = 0;
  while (sent < data.size()) {
    auto const n =
        ::send(fd, data.data() + sent, data.size() - sent, kSendFlags);
    if (n <= 0) {
      break;
    }
    sent += static_cast<std::size_t>(n);
  }
}

class HttpServer {
 public:
  HttpServer(std::string bind_addr,
             std::uint16_t port,
             std::string uds_path,
             HttpHandler handler)
      : bind_addr_(std::move(bind_addr)),
        port_(port),
        uds_path_(std::move(uds_path)),
        handler_(std::move(handler)) {}

  ~HttpServer() { stop(); }

  void stop() {
    running_.store(false);
    if (listen_fd_ >= 0) {
      ::shutdown(listen_fd_, SHUT_RDWR);
      ::close(listen_fd_);
      listen_fd_ = -1;
    }
    if (!uds_path_.empty()) {
      ::unlink(uds_path_.c_str());
    }
  }

  int serve() {
    if (!uds_path_.empty()) {
      listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
      if (listen_fd_ < 0) {
        std::cerr << "socket(AF_UNIX) failed: " << std::strerror(errno) << "\n";
        return 1;
      }
      ::unlink(uds_path_.c_str());
      sockaddr_un addr{};
      addr.sun_family = AF_UNIX;
      if (uds_path_.size() >= sizeof(addr.sun_path)) {
        std::cerr << "UDS path too long (max " << (sizeof(addr.sun_path) - 1)
                  << " bytes): " << uds_path_ << "\n";
        return 1;
      }
      std::memcpy(addr.sun_path, uds_path_.c_str(), uds_path_.size() + 1);
      if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) !=
          0) {
        std::cerr << "bind(UDS) failed: " << std::strerror(errno) << "\n";
        return 1;
      }
    } else {
      listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
      if (listen_fd_ < 0) {
        std::cerr << "socket(AF_INET) failed: " << std::strerror(errno) << "\n";
        return 1;
      }
      int one = 1;
      ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(port_);
      if (::inet_pton(AF_INET, bind_addr_.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
      }
      if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) !=
          0) {
        std::cerr << "bind(TCP " << bind_addr_ << ":" << port_
                  << ") failed: " << std::strerror(errno) << "\n";
        return 1;
      }
    }

    if (::listen(listen_fd_, 64) != 0) {
      std::cerr << "listen() failed: " << std::strerror(errno) << "\n";
      return 1;
    }

    running_.store(true);
    if (!uds_path_.empty()) {
      std::cerr << "nigiri-gateway listening on unix://" << uds_path_ << "\n";
    } else {
      std::cerr << "nigiri-gateway listening on http://" << bind_addr_ << ":"
                << port_ << "\n";
    }

    while (running_.load()) {
      int client_fd = ::accept(listen_fd_, nullptr, nullptr);
      if (client_fd < 0) {
        if (!running_.load()) {
          break;
        }
        if (errno == EINTR) {
          continue;
        }
        continue;
      }

      std::thread([this, client_fd]() {
        auto const raw = read_full_http_request(client_fd);
        auto const req = parse_http_request(raw);
        HttpResponse res;
        try {
          res = handler_(req);
        } catch (std::exception const& e) {
          res.status = 500;
          res.body =
              std::string("{\"ok\":false,\"error\":") + json::quote(e.what()) + "}";
        }
        send_all(client_fd, format_http_response(res));
        ::close(client_fd);
      }).detach();
    }
    return 0;
  }

 private:
  std::string bind_addr_;
  std::uint16_t port_;
  std::string uds_path_;
  HttpHandler handler_;
  int listen_fd_{-1};
  std::atomic<bool> running_{false};
};

}  // namespace rtr::gateway
