#include "Embedder.hpp"
#include "pybind11/detail/common.h"
#include "vector_store.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
void set_embedder_verbose(bool enabled);

PYBIND11_MODULE(cpp_embedder, m) {
  m.doc() = "C++ GGUF embedding engine";
  m.def("set_verbose", &set_embedder_verbose, py::arg("enabled"));

  py::class_<Embedder>(m, "Embedder")
      .def(py::init<const std::string &, int, int>(), py::arg("model_path"),
           py::arg("threads") = 8, py::arg("batch_tokens") = 512)
      .def("embed", &Embedder::embed, py::call_guard<py::gil_scoped_release>())
      .def("embed_batch", &Embedder::embed_batch, py::arg("texts"),
           py::call_guard<py::gil_scoped_release>())
      .def("embed_batch_packed", [](Embedder &self, const std::vector<std::string> &texts) {
        std::vector<std::vector<float>> vectors;
        {
          py::gil_scoped_release release;
          vectors = self.embed_batch(texts);
        }
        py::list result;
        const uint32_t one = 1;
        for (auto &vector : vectors) {
          auto *bytes = reinterpret_cast<char *>(vector.data());
          if (*reinterpret_cast<const char *>(&one) != 1)
            for (size_t i = 0; i < vector.size() * sizeof(float); i += 4)
              std::reverse(bytes + i, bytes + i + 4);
          result.append(py::bytes(bytes, vector.size() * sizeof(float)));
        }
        return result;
      }, py::arg("texts"))
      .def("token_count", &Embedder::token_count, py::arg("text"))
      .def_property_readonly("max_tokens", &Embedder::max_tokens);

  py::class_<VectorStore>(m, "VectorStore")
      .def(py::init<std::size_t, std::size_t>(), py::arg("dim"),
           py::arg("reserve_vectors") = 0)
      .def("add", &VectorStore::add, py::arg("embedding"))
      .def("add_packed", [](VectorStore &self, py::bytes packed) {
        char *data;
        Py_ssize_t size;
        if (PyBytes_AsStringAndSize(packed.ptr(), &data, &size) != 0)
          throw py::error_already_set();
        self.add_packed(data, size);
      }, py::arg("packed"))
      .def("search", &VectorStore::search, py::arg("query"),
           py::arg("threshold"), py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("size", &VectorStore::size)
      .def_property_readonly("dim", &VectorStore::dim);
}
