#include "protocol.hpp"

#include <cmath>
#include <csignal>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <utility>

namespace {
volatile std::sig_atomic_t keep_running = 1;
void on_signal(int) { keep_running = 0; }

struct Record {
    std::string name;
    uint8_t dtype{};
    std::vector<uint32_t> dims;
    std::vector<float> values;
};

struct RoundHeader { uint32_t id{}; uint8_t models{}; uint16_t tensors{}; };

bool send_error(socket_t s, uint32_t round_id, uint16_t code, const std::string& message) {
    std::vector<uint8_t> p; wire::append_u32(p, round_id); wire::append_u16(p, code);
    wire::append_string(p, message);
    return wire::send_frame(s, wire::M6, p);
}

bool read_m1(const wire::Frame& f, RoundHeader& h, std::string& error) {
    try {
        size_t i = 0; h.id = wire::read_u32(f.payload, i); h.models = wire::read_u8(f.payload, i);
        h.tensors = wire::read_u16(f.payload, i);
        if (i != f.payload.size()) { error = "M1 tiene bytes sobrantes"; return false; }
        if (h.models != 3) { error = "esta versión requiere exactamente tres redes"; return false; }
        if (h.tensors == 0 || h.tensors > 4096) { error = "cantidad de tensores inválida (límite: 4096)"; return false; }
        return true;
    } catch (const std::exception& e) { error = e.what(); return false; }
}

bool read_m2(const wire::Frame& f, const RoundHeader& h, uint64_t max_elements,
             std::pair<uint8_t, uint16_t>& key, Record& r, std::string& error) {
    try {
        size_t i = 0; key.first = wire::read_u8(f.payload, i); key.second = wire::read_u16(f.payload, i);
        r.name = wire::read_string(f.payload, i); r.dtype = wire::read_u8(f.payload, i);
        uint8_t rank = wire::read_u8(f.payload, i);
        for (uint8_t d = 0; d < rank; ++d) r.dims.push_back(wire::read_u32(f.payload, i));
        uint32_t byte_count = wire::read_u32(f.payload, i);
        if (key.first >= h.models || key.second >= h.tensors) throw std::runtime_error("M2 identifica una red o un tensor inexistente");
        if (r.name.empty()) throw std::runtime_error("nombre de parámetro vacío");
        if (r.dtype != wire::DTYPE_F32) throw std::runtime_error("esta versión del coordinador admite parámetros float32");
        uint64_t elements = 1;
        for (uint32_t d : r.dims) {
            if (d != 0 && elements > max_elements / d) throw std::runtime_error("tensor supera el límite de elementos");
            elements *= d;
        }
        if (elements > max_elements || elements * sizeof(float) != byte_count)
            throw std::runtime_error("la forma del tensor no coincide con su longitud de datos");
        if (i + byte_count != f.payload.size()) throw std::runtime_error("M2 tiene una longitud de datos inválida");
        r.values.reserve(static_cast<size_t>(elements));
        size_t end = i + byte_count;
        while (i < end) r.values.push_back(wire::read_f32(f.payload, i));
        return true;
    } catch (const std::exception& e) { error = e.what(); return false; }
}

bool read_m3(const wire::Frame& f, uint32_t& round_id, uint32_t& record_count, std::string& error) {
    try {
        size_t i = 0; round_id = wire::read_u32(f.payload, i); record_count = wire::read_u32(f.payload, i);
        if (i != f.payload.size()) { error = "M3 tiene bytes sobrantes"; return false; }
        return true;
    } catch (const std::exception& e) { error = e.what(); return false; }
}

bool same_metadata(const Record& a, const Record& b) {
    return a.name == b.name && a.dtype == b.dtype && a.dims == b.dims && a.values.size() == b.values.size();
}

bool process_round(socket_t client, const wire::Frame& first) {
    RoundHeader h{}; std::string error;
    if (!read_m1(first, h, error)) {
        uint32_t id = 0; if (first.payload.size() >= 4) { size_t p = 0; id = wire::read_u32(first.payload, p); }
        send_error(client, id, 1, error); return false;
    }

    const uint32_t expected_records = static_cast<uint32_t>(h.models) * h.tensors;
    std::map<std::pair<uint8_t, uint16_t>, Record> records;
    std::string round_error;
    uint64_t total_elements = 0;
    constexpr uint64_t max_round_elements = 16u * 1024u * 1024u;
    bool saw_m3 = false;
    uint32_t m3_round = 0, m3_count = 0;
    for (uint32_t received = 0; received <= expected_records; ++received) {
        wire::Frame f;
        if (!wire::recv_frame(client, f)) return false;
        if (f.type == wire::M3) {
            saw_m3 = read_m3(f, m3_round, m3_count, error);
            if (!saw_m3 && round_error.empty()) round_error = error;
            break;
        }
        if (f.type != wire::M2) {
            if (round_error.empty()) round_error = "se esperaba M2 o M3 durante la carga de parámetros";
            continue;
        }
        std::pair<uint8_t, uint16_t> key{}; Record record;
        if (!read_m2(f, h, 16u * 1024u * 1024u, key, record, error)) {
            if (round_error.empty()) round_error = error;
            continue;
        }
        if (std::any_of(record.values.begin(), record.values.end(), [](float v) { return !std::isfinite(v); })) {
            if (round_error.empty()) round_error = "se recibió un parámetro con NaN o infinito";
            continue;
        }
        if (record.values.size() > max_round_elements - total_elements) {
            if (round_error.empty()) round_error = "la ronda supera el límite total de parámetros";
            continue;
        }
        total_elements += record.values.size();
        if (!records.emplace(key, std::move(record)).second && round_error.empty())
            round_error = "se recibió dos veces el mismo tensor de una red";
    }
    if (!saw_m3 && round_error.empty()) round_error = "no se recibió un M3 válido";
    if (saw_m3 && m3_round != h.id && round_error.empty()) round_error = "el identificador de ronda de M3 no coincide con M1";
    if (saw_m3 && m3_count != expected_records && round_error.empty()) round_error = "M3 informa una cantidad de parámetros inesperada";
    if (records.size() != expected_records && round_error.empty()) round_error = "faltan parámetros en la ronda";

    std::vector<Record> averages;
    if (round_error.empty()) {
        averages.reserve(h.tensors);
        for (uint16_t tensor_id = 0; tensor_id < h.tensors; ++tensor_id) {
            auto base = records.find({0, tensor_id});
            if (base == records.end()) { round_error = "falta un tensor de la red 0"; break; }
            Record average = base->second;
            for (uint8_t model = 1; model < h.models; ++model) {
                auto it = records.find({model, tensor_id});
                if (it == records.end()) { round_error = "falta un tensor de una red"; break; }
                if (!same_metadata(average, it->second)) { round_error = "nombres, tipos o formas incompatibles entre redes"; break; }
            }
            if (!round_error.empty()) break;
            for (size_t value_index = 0; value_index < average.values.size(); ++value_index) {
                double sum = 0.0;
                for (uint8_t model = 0; model < h.models; ++model) {
                    auto it = records.find({model, tensor_id});
                    sum += it->second.values[value_index];
                }
                average.values[value_index] = static_cast<float>(sum / h.models);
            }
            averages.push_back(std::move(average));
        }
    }
    if (!round_error.empty()) { send_error(client, h.id, 2, round_error); return true; }

    for (uint16_t tensor_id = 0; tensor_id < h.tensors; ++tensor_id) {
        const auto& r = averages[tensor_id]; std::vector<uint8_t> p;
        wire::append_u16(p, tensor_id); wire::append_string(p, r.name); wire::append_u8(p, r.dtype);
        wire::append_u8(p, static_cast<uint8_t>(r.dims.size()));
        for (uint32_t d : r.dims) wire::append_u32(p, d);
        wire::append_u32(p, static_cast<uint32_t>(r.values.size() * sizeof(float)));
        for (float v : r.values) wire::append_f32(p, v);
        if (!wire::send_frame(client, wire::M4, p)) return false;
    }
    std::vector<uint8_t> p5; wire::append_u32(p5, h.id); wire::append_u8(p5, 0); wire::append_u32(p5, h.tensors);
    return wire::send_frame(client, wire::M5, p5);
}

socket_t make_listener(const std::string& host, uint16_t port) {
    addrinfo hints{}; hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
    addrinfo* result = nullptr; std::string service = std::to_string(port);
    const char* node = host.empty() || host == "0.0.0.0" ? nullptr : host.c_str();
    int rc = getaddrinfo(node, service.c_str(), &hints, &result);
    if (rc != 0) throw std::runtime_error("no se pudo resolver la dirección local");
    socket_t listener = invalid_socket;
    for (addrinfo* p = result; p; p = p->ai_next) {
        listener = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (listener == invalid_socket) continue;
        int yes = 1; setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
        if (::bind(listener, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0 && ::listen(listener, 8) == 0) break;
        close_socket(listener); listener = invalid_socket;
    }
    freeaddrinfo(result);
        if (listener == invalid_socket) throw std::runtime_error("no se pudo abrir el puerto " + service);
    return listener;
}

} // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1"; uint16_t port = 5000;
    try {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--host" && i + 1 < argc) host = argv[++i];
            else if (arg == "--port" && i + 1 < argc) {
                unsigned long value = std::stoul(argv[++i]);
                if (value == 0 || value > UINT16_MAX) throw std::runtime_error("puerto fuera de rango");
                port = static_cast<uint16_t>(value);
            } else if (arg == "--help") {
                std::cout << "Uso: coordinator_server [--host 127.0.0.1] [--port 5000]\n"; return 0;
            } else throw std::runtime_error("argumento desconocido: " + arg);
        }
        socket_startup();
        std::signal(SIGINT, on_signal);
        socket_t listener = make_listener(host, port);
        std::cout << "Coordinador escuchando en " << host << ":" << port << std::endl;
        while (keep_running) {
            sockaddr_storage address{};
#ifdef _WIN32
            int address_len = sizeof(address);
#else
            socklen_t address_len = sizeof(address);
#endif
            socket_t client = ::accept(listener, reinterpret_cast<sockaddr*>(&address), &address_len);
            if (client == invalid_socket) {
                if (keep_running) std::cerr << "No se pudo aceptar la conexión (" << socket_error() << ")\n";
                continue;
            }
            std::cout << "Cliente conectado" << std::endl;
            while (keep_running) {
                wire::Frame first;
                try {
                    if (!wire::recv_frame(client, first)) break;
                    if (first.type != wire::M1) {
                        send_error(client, 0, 1, "se esperaba M1 al comienzo de una ronda"); break;
                    }
                    if (!process_round(client, first)) break;
                } catch (const std::exception& e) {
                    std::cerr << "Error de protocolo: " << e.what() << std::endl;
                    send_error(client, 0, 1, e.what()); break;
                }
            }
            close_socket(client); std::cout << "Cliente desconectado" << std::endl;
        }
        close_socket(listener); socket_cleanup(); return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl; socket_cleanup(); return 1;
    }
}
