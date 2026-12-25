// fx_run DIR STAGE IN_DIR OUT_DIR: runs an nvcr.fx.v1 program on raw tensors.
// Each input IN_DIR/<name>.bin is int32 little-endian with a 3 x int32 header (C, H, W);
// outputs are written the same way to OUT_DIR/<name>.bin.
// build: g++ -std=c++20 -O2 -fopenmp -I ~/NVCR/src -I ~/NVCR/include scripts/fx_run.cpp ~/NVCR/src/deterministic/fx_program.cpp \
//   ~/NVCR/src/deterministic/fx.cpp ~/NVCR/src/common/{json,error,sha256}.cpp -o fx_run
#include "deterministic/fx_program.hpp"

#include <fstream>
#include <iostream>

namespace fx = nvcr::deterministic::fx;

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    auto program = fx::load_program(argv[1], argv[2]);
    if (!program) {
        std::cerr << program.error().describe() << '\n';
        return 1;
    }
    std::vector<fx::Tensor> inputs;
    for (const auto id : program.value().inputs) {
        std::ifstream in(std::string(argv[3]) + "/" + program.value().tensor_names[id] + ".bin", std::ios::binary);
        fx::Tensor t;
        in.read(reinterpret_cast<char*>(&t.channels), 4);
        in.read(reinterpret_cast<char*>(&t.height), 4);
        in.read(reinterpret_cast<char*>(&t.width), 4);
        t.values.resize(static_cast<std::size_t>(t.channels) * t.plane());
        in.read(reinterpret_cast<char*>(t.values.data()), static_cast<std::streamsize>(t.values.size() * 4));
        if (!in) {
            std::cerr << "cannot read input " << program.value().tensor_names[id] << '\n';
            return 1;
        }
        inputs.push_back(std::move(t));
    }
    auto outputs = fx::run(program.value(), inputs);
    if (!outputs) {
        std::cerr << outputs.error().describe() << '\n';
        return 1;
    }
    for (std::size_t i = 0; i < outputs.value().size(); ++i) {
        const auto& t = outputs.value()[i];
        std::ofstream out(std::string(argv[4]) + "/" + program.value().tensor_names[program.value().outputs[i]] + ".bin",
                          std::ios::binary);
        out.write(reinterpret_cast<const char*>(&t.channels), 4);
        out.write(reinterpret_cast<const char*>(&t.height), 4);
        out.write(reinterpret_cast<const char*>(&t.width), 4);
        out.write(reinterpret_cast<const char*>(t.values.data()), static_cast<std::streamsize>(t.values.size() * 4));
    }
    return 0;
}
