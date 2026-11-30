#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
constexpr socket_t invalid_socket = INVALID_SOCKET;
inline void close_socket(socket_t s)
{
    if (s != invalid_socket)
        closesocket(s);
}
inline int socket_error()
{
    return WSAGetLastError();
}
inline bool would_block(int e)
{
    return e == WSAEWOULDBLOCK || e == WSAEINTR;
}
inline int send_chunk(socket_t s, const char* p, int n)
{
    return ::send(s, p, n, 0);
}
inline int recv_chunk(socket_t s, char* p, int n)
{
    return ::recv(s, p, n, 0);
}
inline void socket_startup()
{
    WSADATA data{};
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0)
        throw std::runtime_error("WSAStartup falló");
}
inline void socket_cleanup()
{
    WSACleanup();
}
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using socket_t = int;
constexpr socket_t invalid_socket = -1;
inline void close_socket(socket_t s)
{
    if (s != invalid_socket)
        ::close(s);
}
inline int socket_error()
{
    return errno;
}
inline bool would_block(int e)
{
    return e == EAGAIN || e == EWOULDBLOCK || e == EINTR;
}
inline int send_chunk(socket_t s, const char* p, int n)
{
#ifdef MSG_NOSIGNAL
    return static_cast<int>(::send(s, p, static_cast<size_t>(n), MSG_NOSIGNAL));
#else
    return static_cast<int>(::send(s, p, static_cast<size_t>(n), 0));
#endif
}
inline int recv_chunk(socket_t s, char* p, int n)
{
    return static_cast<int>(::recv(s, p, static_cast<size_t>(n), 0));
}
inline void socket_startup()
{
}
inline void socket_cleanup()
{
}
#endif

namespace wire
{
// M1 inicia una ronda, M2 envía parámetros, M3 termina la carga,
// M4 devuelve el promedio, M5 confirma la ronda y M6 comunica un error.
constexpr uint8_t M1 = 0x01;
constexpr uint8_t M2 = 0x02;
constexpr uint8_t M3 = 0x03;
constexpr uint8_t M4 = 0x04;
constexpr uint8_t M5 = 0x05;
constexpr uint8_t M6 = 0x06;

constexpr uint8_t DTYPE_F32 = 1;
constexpr uint8_t DTYPE_F64 = 2;
constexpr uint32_t MAX_PAYLOAD = 64u * 1024u * 1024u;

inline void append_u8(std::vector<uint8_t>& b, uint8_t v)
{
    b.push_back(v);
}
inline void append_u16(std::vector<uint8_t>& b, uint16_t v)
{
    b.push_back(static_cast<uint8_t>(v));
    b.push_back(static_cast<uint8_t>(v >> 8));
}
inline void append_u32(std::vector<uint8_t>& b, uint32_t v)
{
    for (int i = 0; i < 4; ++i)
        b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void append_f32(std::vector<uint8_t>& b, float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    append_u32(b, bits);
}
inline uint8_t read_u8(const std::vector<uint8_t>& b, size_t& p)
{
    if (p + 1 > b.size())
        throw std::runtime_error("el contenido del mensaje está incompleto");
    return b[p++];
}
inline uint16_t read_u16(const std::vector<uint8_t>& b, size_t& p)
{
    if (p + 2 > b.size())
        throw std::runtime_error("el contenido del mensaje está incompleto");
    uint16_t v = static_cast<uint16_t>(b[p]) | static_cast<uint16_t>(b[p + 1] << 8);
    p += 2;
    return v;
}
inline uint32_t read_u32(const std::vector<uint8_t>& b, size_t& p)
{
    if (p + 4 > b.size())
        throw std::runtime_error("el contenido del mensaje está incompleto");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= static_cast<uint32_t>(b[p + i]) << (8 * i);
    p += 4;
    return v;
}
inline float read_f32(const std::vector<uint8_t>& b, size_t& p)
{
    uint32_t bits = read_u32(b, p);
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}
inline void append_string(std::vector<uint8_t>& b, const std::string& s)
{
    if (s.size() > UINT16_MAX)
        throw std::runtime_error("el nombre del parámetro es demasiado largo");
    append_u16(b, static_cast<uint16_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}
inline std::string read_string(const std::vector<uint8_t>& b, size_t& p)
{
    auto n = read_u16(b, p);
    if (p + n > b.size())
        throw std::runtime_error("el nombre del parámetro está incompleto");
    std::string s(reinterpret_cast<const char*>(b.data() + p), n);
    p += n;
    return s;
}

inline bool send_all(socket_t s, const uint8_t* data, size_t len)
{
    size_t sent = 0;
    while (sent < len)
    {
        int chunk = static_cast<int>(std::min<size_t>(len - sent, INT_MAX));
        int n = send_chunk(s, reinterpret_cast<const char*>(data + sent), chunk);
        if (n <= 0)
            return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}
inline bool recv_exact(socket_t s, uint8_t* data, size_t len)
{
    size_t got = 0;
    while (got < len)
    {
        int chunk = static_cast<int>(std::min<size_t>(len - got, INT_MAX));
        int n = recv_chunk(s, reinterpret_cast<char*>(data + got), chunk);
        if (n <= 0)
            return false;
        got += static_cast<size_t>(n);
    }
    return true;
}
struct Frame
{
    uint8_t type{};
    std::vector<uint8_t> payload;
};
inline bool send_frame(socket_t s, uint8_t type, const std::vector<uint8_t>& payload)
{
    if (payload.size() > MAX_PAYLOAD)
        throw std::runtime_error("el contenido del mensaje supera el límite de 64 MiB");
    // Cada mensaje tiene un tipo de 1 byte y una longitud de contenido de 4 bytes.
    std::vector<uint8_t> h;
    h.reserve(5);
    h.push_back(type);
    append_u32(h, static_cast<uint32_t>(payload.size()));
    return send_all(s, h.data(), h.size()) &&
           (payload.empty() || send_all(s, payload.data(), payload.size()));
}
inline bool recv_frame(socket_t s, Frame& f)
{
    std::array<uint8_t, 5> h{};
    if (!recv_exact(s, h.data(), h.size()))
        return false;
    size_t p = 1;
    std::vector<uint8_t> hv(h.begin(), h.end());
    uint32_t n = read_u32(hv, p);
    if (n > MAX_PAYLOAD)
        throw std::runtime_error("el mensaje recibido supera el límite de 64 MiB");
    f.type = h[0];
    f.payload.resize(n);
    return n == 0 || recv_exact(s, f.payload.data(), n);
}
}  // namespace wire
