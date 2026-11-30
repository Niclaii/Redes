#include <cmath>
#include <csignal>
#include <iostream>
#include <map>
#include <set>
#include <utility>

#include "protocol.hpp"

namespace
{
constexpr uint8_t kExpectedClients = 3;

volatile std::sig_atomic_t keep_running = 1;
void on_signal(int)
{
    keep_running = 0;
}

struct Record
{
    std::string name;
    uint8_t dtype{};
    std::vector<uint32_t> dims;
    std::vector<float> values;
};

struct RoundHeader
{
    uint32_t round_id{};
    uint8_t client_count{};
    uint16_t parameter_count{};
};

bool send_error(socket_t s, uint32_t round_id, uint16_t code, const std::string& message)
{
    std::vector<uint8_t> p;
    wire::append_u32(p, round_id);
    wire::append_u16(p, code);
    wire::append_string(p, message);
    return wire::send_frame(s, wire::M6, p);
}

bool read_m1(const wire::Frame& f, RoundHeader& h, std::string& error)
{
    try
    {
        size_t i = 0;
        h.round_id = wire::read_u32(f.payload, i);
        h.client_count = wire::read_u8(f.payload, i);
        h.parameter_count = wire::read_u16(f.payload, i);
        if (i != f.payload.size())
        {
            error = "M1 tiene bytes sobrantes";
            return false;
        }
        if (h.client_count != kExpectedClients)
        {
            error = "esta versión requiere exactamente tres clientes";
            return false;
        }
        if (h.parameter_count == 0 || h.parameter_count > 4096)
        {
            error = "cantidad de tensores inválida (límite: 4096)";
            return false;
        }
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
}

bool read_m2(const wire::Frame& f, const RoundHeader& h, uint64_t max_elements,
             std::pair<uint8_t, uint16_t>& key, Record& r, std::string& error)
{
    try
    {
        size_t i = 0;
        key.first = wire::read_u8(f.payload, i);
        key.second = wire::read_u16(f.payload, i);
        r.name = wire::read_string(f.payload, i);
        r.dtype = wire::read_u8(f.payload, i);
        uint8_t rank = wire::read_u8(f.payload, i);
        for (uint8_t d = 0; d < rank; ++d)
            r.dims.push_back(wire::read_u32(f.payload, i));
        uint32_t byte_count = wire::read_u32(f.payload, i);
        if (key.first >= h.client_count || key.second >= h.parameter_count)
            throw std::runtime_error("M2 señala un cliente o parámetro inexistente");
        if (r.name.empty())
            throw std::runtime_error("nombre de parámetro vacío");
        if (r.dtype != wire::DTYPE_F32)
            throw std::runtime_error("el coordinador solo admite parámetros float32");
        uint64_t elements = 1;
        for (uint32_t d : r.dims)
        {
            if (d != 0 && elements > max_elements / d)
                throw std::runtime_error("tensor supera el límite de elementos");
            elements *= d;
        }
        if (elements > max_elements || elements * sizeof(float) != byte_count)
            throw std::runtime_error("la forma del parámetro no coincide con sus datos");
        if (i + byte_count != f.payload.size())
            throw std::runtime_error("M2 tiene una longitud de datos inválida");
        r.values.reserve(static_cast<size_t>(elements));
        size_t end = i + byte_count;
        while (i < end)
            r.values.push_back(wire::read_f32(f.payload, i));
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
}

bool read_m3(const wire::Frame& f, uint32_t& round_id, uint32_t& record_count, std::string& error)
{
    try
    {
        size_t i = 0;
        round_id = wire::read_u32(f.payload, i);
        record_count = wire::read_u32(f.payload, i);
        if (i != f.payload.size())
        {
            error = "M3 tiene bytes sobrantes";
            return false;
        }
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        return false;
    }
}

bool same_metadata(const Record& a, const Record& b)
{
    return a.name == b.name && a.dtype == b.dtype && a.dims == b.dims &&
           a.values.size() == b.values.size();
}

bool process_round(const std::array<socket_t, 3>& clients)
{
    std::array<RoundHeader, 3> headers{};
    std::array<std::string, 3> errors{};
    std::string round_error;
    // Las tres laptops deben anunciar la misma ronda y la misma estructura de red.
    for (size_t connection_index = 0; connection_index < clients.size(); ++connection_index)
    {
        wire::Frame first;
        if (!wire::recv_frame(clients[connection_index], first))
            return false;
        if (first.type != wire::M1 ||
            !read_m1(first, headers[connection_index], errors[connection_index]))
        {
            round_error = errors[connection_index].empty()
                              ? "se esperaba M1 al comienzo de la ronda"
                              : errors[connection_index];
            break;
        }
        if (headers[connection_index].client_count != kExpectedClients)
        {
            round_error = "se requieren tres clientes registrados";
            break;
        }
        if (connection_index &&
            (headers[connection_index].round_id != headers[0].round_id ||
             headers[connection_index].parameter_count != headers[0].parameter_count))
        {
            round_error = "los clientes no están sincronizados en la misma ronda o arquitectura";
            break;
        }
    }
    if (!round_error.empty())
    {
        for (auto client : clients)
            send_error(client, headers[0].round_id, 1, round_error);
        return false;
    }

    const RoundHeader h = headers[0];
    std::map<std::pair<uint8_t, uint16_t>, Record> records;
    std::set<uint8_t> registered_ids;
    uint64_t total_elements = 0;
    constexpr uint64_t max_round_elements = 16u * 1024u * 1024u;
    // Cada M2 incluye el ID de la laptop que envía sus parámetros.
    for (size_t connection_index = 0; connection_index < clients.size() && round_error.empty();
         ++connection_index)
    {
        bool saw_m3 = false;
        uint32_t m3_round = 0, m3_count = 0;
        int registered_id = -1;
        for (uint32_t received = 0; received <= h.parameter_count; ++received)
        {
            wire::Frame f;
            if (!wire::recv_frame(clients[connection_index], f))
                return false;
            if (f.type == wire::M3)
            {
                saw_m3 = read_m3(f, m3_round, m3_count, round_error);
                break;
            }
            if (f.type != wire::M2)
            {
                round_error = "se esperaba M2 o M3";
                break;
            }
            std::pair<uint8_t, uint16_t> key{};
            Record record;
            if (!read_m2(f, h, 16u * 1024u * 1024u, key, record, round_error))
                break;
            if (registered_id < 0)
            {
                registered_id = key.first;
                if (!registered_ids.insert(key.first).second)
                {
                    round_error = "dos conexiones usan el mismo client-id";
                    break;
                }
            }
            else if (key.first != registered_id)
            {
                round_error = "un cliente envió IDs de red distintos";
                break;
            }
            if (std::any_of(record.values.begin(), record.values.end(),
                            [](float v) { return !std::isfinite(v); }))
            {
                round_error = "se recibió un parámetro con NaN o infinito";
                break;
            }
            if (record.values.size() > max_round_elements - total_elements)
            {
                round_error = "la ronda supera el límite total de parámetros";
                break;
            }
            total_elements += record.values.size();
            if (!records.emplace(key, std::move(record)).second)
            {
                round_error = "tensor duplicado";
                break;
            }
        }
        if (round_error.empty() &&
            (!saw_m3 || m3_round != h.round_id || m3_count != h.parameter_count))
            round_error = "M3 inválido o cantidad de tensores inesperada";
        if (round_error.empty() && registered_id < 0)
            round_error = "cliente sin tensores";
    }
    if (round_error.empty() && registered_ids.size() != kExpectedClients)
        round_error = "se requieren los client-id 0, 1 y 2";
    if (round_error.empty() &&
        records.size() != static_cast<size_t>(kExpectedClients * h.parameter_count))
        round_error = "faltan parámetros de algún cliente";

    std::vector<Record> averages;
    if (round_error.empty())
    {
        // Calcula el promedio aritmético de cada valor, con el mismo peso por laptop.
        averages.reserve(h.parameter_count);
        for (uint16_t tensor_id = 0; tensor_id < h.parameter_count; ++tensor_id)
        {
            auto base = records.find({0, tensor_id});
            if (base == records.end())
            {
                round_error = "falta un tensor de la red 0";
                break;
            }
            Record average = base->second;
            for (uint8_t model = 1; model < h.client_count; ++model)
            {
                auto it = records.find({model, tensor_id});
                if (it == records.end())
                {
                    round_error = "falta un tensor de una red";
                    break;
                }
                if (!same_metadata(average, it->second))
                {
                    round_error = "nombres, tipos o formas incompatibles entre redes";
                    break;
                }
            }
            if (!round_error.empty())
                break;
            for (size_t value_index = 0; value_index < average.values.size(); ++value_index)
            {
                double sum = 0.0;
                for (uint8_t model = 0; model < h.client_count; ++model)
                {
                    auto it = records.find({model, tensor_id});
                    sum += it->second.values[value_index];
                }
                average.values[value_index] = static_cast<float>(sum / h.client_count);
            }
            averages.push_back(std::move(average));
        }
    }
    if (!round_error.empty())
    {
        for (auto client : clients)
            send_error(client, h.round_id, 2, round_error);
        return true;
    }
    // Devuelve el mismo promedio a cada laptop para que empiece la siguiente ronda.
    for (auto client : clients)
    {
        for (uint16_t tensor_id = 0; tensor_id < h.parameter_count; ++tensor_id)
        {
            const auto& r = averages[tensor_id];
            std::vector<uint8_t> p;
            wire::append_u16(p, tensor_id);
            wire::append_string(p, r.name);
            wire::append_u8(p, r.dtype);
            wire::append_u8(p, static_cast<uint8_t>(r.dims.size()));
            for (uint32_t d : r.dims)
                wire::append_u32(p, d);
            wire::append_u32(p, static_cast<uint32_t>(r.values.size() * sizeof(float)));
            for (float v : r.values)
                wire::append_f32(p, v);
            if (!wire::send_frame(client, wire::M4, p))
                return false;
        }
        std::vector<uint8_t> p5;
        wire::append_u32(p5, h.round_id);
        wire::append_u8(p5, 0);
        wire::append_u32(p5, h.parameter_count);
        if (!wire::send_frame(client, wire::M5, p5))
            return false;
    }
    return true;
}

socket_t make_listener(const std::string& host, uint16_t port)
{
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* result = nullptr;
    std::string service = std::to_string(port);
    const char* node = host.empty() || host == "0.0.0.0" ? nullptr : host.c_str();
    int rc = getaddrinfo(node, service.c_str(), &hints, &result);
    if (rc != 0)
        throw std::runtime_error("no se pudo resolver la dirección local");
    socket_t listener = invalid_socket;
    for (addrinfo* p = result; p; p = p->ai_next)
    {
        listener = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (listener == invalid_socket)
            continue;
        int yes = 1;
        setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes),
                   sizeof(yes));
        if (::bind(listener, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0 &&
            ::listen(listener, 8) == 0)
            break;
        close_socket(listener);
        listener = invalid_socket;
    }
    freeaddrinfo(result);
    if (listener == invalid_socket)
        throw std::runtime_error("no se pudo abrir el puerto " + service);
    return listener;
}

}  // namespace

int main(int argc, char** argv)
{
    std::string host = "127.0.0.1";
    uint16_t port = 5000;
    try
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];
            if (arg == "--host" && i + 1 < argc)
                host = argv[++i];
            else if (arg == "--port" && i + 1 < argc)
            {
                unsigned long value = std::stoul(argv[++i]);
                if (value == 0 || value > UINT16_MAX)
                    throw std::runtime_error("puerto fuera de rango");
                port = static_cast<uint16_t>(value);
            }
            else if (arg == "--help")
            {
                std::cout << "Uso: coordinator_server [--host 127.0.0.1] [--port 5000]\n";
                return 0;
            }
            else
                throw std::runtime_error("argumento desconocido: " + arg);
        }
        socket_startup();
        std::signal(SIGINT, on_signal);
        socket_t listener = make_listener(host, port);
        std::cout << "Coordinador escuchando en " << host << ":" << port << std::endl;
        // Mantiene una conexión TCP abierta por laptop durante todo el entrenamiento.
        std::array<socket_t, kExpectedClients> clients{invalid_socket, invalid_socket,
                                                       invalid_socket};
        for (size_t i = 0; i < clients.size(); ++i)
        {
            sockaddr_storage address{};
#ifdef _WIN32
            int address_len = sizeof(address);
#else
            socklen_t address_len = sizeof(address);
#endif
            clients[i] = ::accept(listener, reinterpret_cast<sockaddr*>(&address), &address_len);
            if (clients[i] == invalid_socket)
                throw std::runtime_error("falló accept esperando los tres clientes");
            std::cout << "Cliente conectado (" << (i + 1) << "/3)" << std::endl;
        }
        while (keep_running)
        {
            try
            {
                if (!process_round(clients))
                    break;
                std::cout << "Ronda federada completada" << std::endl;
            }
            catch (const std::exception& e)
            {
                std::cerr << "Error de protocolo: " << e.what() << std::endl;
                break;
            }
        }
        for (auto client : clients)
            close_socket(client);
        close_socket(listener);
        socket_cleanup();
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        socket_cleanup();
        return 1;
    }
}
