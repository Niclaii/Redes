#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "protocol.hpp"

namespace py = pybind11;

namespace
{
struct TensorView
{
    std::string name;
    std::vector<uint32_t> dims;
    std::vector<float> values;
};

struct TensorResult
{
    std::vector<uint32_t> dims;
    std::vector<float> values;
};

using TensorMap = std::map<std::string, TensorView>;

TensorMap parse_model(const py::dict& model)
{
    TensorMap tensors;
    for (auto item : model)
    {
        if (!py::isinstance<py::str>(item.first))
            throw std::runtime_error("los nombres de tensor deben ser texto");

        const std::string name = py::cast<std::string>(item.first);
        py::array original = py::array::ensure(item.second);
        if (!original || !original.dtype().is(py::dtype::of<float>()))
            throw std::runtime_error("el parámetro " + name + " debe ser float32");

        auto array =
            py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(original);
        if (!array)
            throw std::runtime_error("no se pudo leer el tensor " + name);

        TensorView tensor;
        tensor.name = name;
        for (py::ssize_t axis = 0; axis < array.ndim(); ++axis)
        {
            const auto dimension = array.shape(axis);
            if (dimension < 0 || static_cast<uint64_t>(dimension) > UINT32_MAX)
                throw std::runtime_error("dimensión no soportada en " + name);
            tensor.dims.push_back(static_cast<uint32_t>(dimension));
        }

        const size_t element_count = static_cast<size_t>(array.size());
        tensor.values.assign(array.data(), array.data() + element_count);
        tensors.emplace(name, std::move(tensor));
    }

    if (tensors.empty())
        throw std::runtime_error("la red no contiene parámetros");
    if (tensors.size() > UINT16_MAX)
        throw std::runtime_error("demasiados tensores para el protocolo");
    return tensors;
}

std::vector<uint8_t> make_tensor_payload(uint8_t client_id, uint16_t tensor_id, const TensorView& t)
{
    std::vector<uint8_t> p;
    wire::append_u8(p, client_id);
    wire::append_u16(p, tensor_id);
    wire::append_string(p, t.name);
    wire::append_u8(p, wire::DTYPE_F32);
    if (t.dims.size() > UINT8_MAX)
        throw std::runtime_error("rango de tensor no soportado");
    wire::append_u8(p, static_cast<uint8_t>(t.dims.size()));
    for (uint32_t d : t.dims)
        wire::append_u32(p, d);
    if (t.values.size() > UINT32_MAX / sizeof(float))
        throw std::runtime_error("tensor demasiado grande");
    wire::append_u32(p, static_cast<uint32_t>(t.values.size() * sizeof(float)));
    for (float v : t.values)
        wire::append_f32(p, v);
    return p;
}

std::string decode_error(const std::vector<uint8_t>& p)
{
    size_t i = 0;
    uint32_t round_id = wire::read_u32(p, i);
    (void)round_id;
    uint16_t code = wire::read_u16(p, i);
    std::string message = wire::read_string(p, i);
    if (i != p.size())
        throw std::runtime_error("M6 contiene bytes sobrantes");
    return "coordinador rechazó la ronda (código " + std::to_string(code) + "): " + message;
}

class ClientTCP
{
   public:
    ClientTCP(const std::string& host, uint16_t port, int timeout_ms)
    {
        socket_startup();
        started_ = true;
        try
        {
            addrinfo hints{};
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            addrinfo* result = nullptr;
            auto service = std::to_string(port);
            int rc = getaddrinfo(host.c_str(), service.c_str(), &hints, &result);
            if (rc != 0)
                throw std::runtime_error("no se pudo resolver el coordinador " + host);
            for (addrinfo* p = result; p; p = p->ai_next)
            {
                socket_ = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
                if (socket_ == invalid_socket)
                    continue;
                if (::connect(socket_, p->ai_addr, static_cast<int>(p->ai_addrlen)) == 0)
                    break;
                close_socket(socket_);
                socket_ = invalid_socket;
            }
            freeaddrinfo(result);
            if (socket_ == invalid_socket)
                throw std::runtime_error("no se pudo conectar con " + host + ":" + service);
            if (timeout_ms > 0)
                set_timeout(timeout_ms);
        }
        catch (...)
        {
            close();
            throw;
        }
    }
    ~ClientTCP()
    {
        close();
    }
    ClientTCP(const ClientTCP&) = delete;
    ClientTCP& operator=(const ClientTCP&) = delete;

    py::dict synchronize(const py::dict& input_model, uint32_t round_id, uint8_t client_id)
    {
        if (socket_ == invalid_socket)
            throw std::runtime_error("la conexión TCP está cerrada");
        if (client_id > 2)
            throw std::runtime_error("el ID de esta laptop debe ser 0, 1 o 2");
        const TensorMap model = parse_model(input_model);
        const uint16_t tensor_count = static_cast<uint16_t>(model.size());

        // M1 inicia la ronda. Cada M2 envía un parámetro con el ID de esta laptop.
        std::vector<uint8_t> p1;
        wire::append_u32(p1, round_id);
        wire::append_u8(p1, 3);
        wire::append_u16(p1, tensor_count);
        send_or_throw(wire::M1, p1);

        uint16_t send_tensor_id = 0;
        for (const auto& entry : model)
        {
            auto p2 = make_tensor_payload(client_id, send_tensor_id++, entry.second);
            send_or_throw(wire::M2, p2);
        }
        std::vector<uint8_t> p3;
        wire::append_u32(p3, round_id);
        wire::append_u32(p3, static_cast<uint32_t>(tensor_count));
        send_or_throw(wire::M3, p3);

        // Lee los promedios (M4) y verifica que el coordinador confirmó la ronda (M5).
        std::map<uint16_t, TensorResult> results;
        for (uint16_t received = 0; received < tensor_count; ++received)
        {
            wire::Frame f = receive_or_throw();
            if (f.type == wire::M6)
                throw std::runtime_error(decode_error(f.payload));
            if (f.type != wire::M4)
                throw std::runtime_error("se esperaba M4 del coordinador");
            size_t i = 0;
            uint16_t tensor_id = wire::read_u16(f.payload, i);
            std::string name = wire::read_string(f.payload, i);
            uint8_t dtype = wire::read_u8(f.payload, i);
            uint8_t rank = wire::read_u8(f.payload, i);
            std::vector<uint32_t> dims;
            for (uint8_t d = 0; d < rank; ++d)
                dims.push_back(wire::read_u32(f.payload, i));
            uint32_t byte_count = wire::read_u32(f.payload, i);
            if (dtype != wire::DTYPE_F32 || byte_count % sizeof(float) != 0 ||
                i + byte_count != f.payload.size())
                throw std::runtime_error("M4 tiene tipo o longitud incompatible");
            if (tensor_id >= tensor_count || results.count(tensor_id))
                throw std::runtime_error("M4 contiene un tensor duplicado o desconocido");
            auto expected = std::next(model.begin(), tensor_id);
            if (expected->first != name || expected->second.dims != dims ||
                expected->second.values.size() * sizeof(float) != byte_count)
                throw std::runtime_error("M4 no coincide con el parámetro enviado: " + name);
            TensorResult tr;
            tr.dims = std::move(dims);
            tr.values.reserve(byte_count / sizeof(float));
            for (size_t end = i + byte_count; i < end;)
                tr.values.push_back(wire::read_f32(f.payload, i));
            results.emplace(tensor_id, std::move(tr));
        }
        wire::Frame f = receive_or_throw();
        if (f.type == wire::M6)
            throw std::runtime_error(decode_error(f.payload));
        if (f.type != wire::M5)
            throw std::runtime_error("se esperaba M5 del coordinador");
        size_t j = 0;
        uint32_t response_round = wire::read_u32(f.payload, j);
        uint8_t status = wire::read_u8(f.payload, j);
        uint32_t count = wire::read_u32(f.payload, j);
        if (j != f.payload.size() || response_round != round_id || status != 0 ||
            count != tensor_count)
            throw std::runtime_error("M5 inválido o no corresponde a la ronda actual");

        py::dict averaged;
        uint16_t tensor_id = 0;
        for (const auto& entry : model)
        {
            const auto& tr = results.at(tensor_id++);
            std::vector<py::ssize_t> shape;
            shape.reserve(tr.dims.size());
            for (auto d : tr.dims)
                shape.push_back(static_cast<py::ssize_t>(d));
            py::array_t<float> array(shape);
            std::copy(tr.values.begin(), tr.values.end(), array.mutable_data());
            averaged[py::str(entry.first)] = std::move(array);
        }
        return averaged;
    }

    void close()
    {
        if (socket_ != invalid_socket)
        {
            close_socket(socket_);
            socket_ = invalid_socket;
        }
        if (started_)
        {
            socket_cleanup();
            started_ = false;
        }
    }

   private:
    socket_t socket_ = invalid_socket;
    bool started_ = false;
    void set_timeout(int ms)
    {
#ifdef _WIN32
        DWORD t = static_cast<DWORD>(ms);
        setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&t), sizeof(t));
        setsockopt(socket_, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&t), sizeof(t));
#else
        timeval t{};
        t.tv_sec = ms / 1000;
        t.tv_usec = (ms % 1000) * 1000;
        setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof(t));
        setsockopt(socket_, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof(t));
#endif
    }
    void send_or_throw(uint8_t type, const std::vector<uint8_t>& p)
    {
        if (!wire::send_frame(socket_, type, p))
            throw std::runtime_error("falló el envío por TCP");
    }
    wire::Frame receive_or_throw()
    {
        wire::Frame f;
        if (!wire::recv_frame(socket_, f))
            throw std::runtime_error("el coordinador cerró la conexión antes de responder");
        return f;
    }
};
}  // namespace

PYBIND11_MODULE(federated_client, m)
{
    m.doc() = "Cliente TCP para sincronizar parámetros de redes federadas";
    py::class_<ClientTCP>(m, "ClientTCP")
        .def(py::init<const std::string&, uint16_t, int>(), py::arg("host") = "127.0.0.1",
             py::arg("port") = 5000, py::arg("timeout_ms") = 120000)
        .def("synchronize", &ClientTCP::synchronize, py::arg("model"), py::arg("round_id"),
             py::arg("client_id"))
        .def("close", &ClientTCP::close);
}
