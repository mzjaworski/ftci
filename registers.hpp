//
// Created by matthew on 9/18/24.
//

#ifndef REGISTERS_HPP
#define REGISTERS_HPP

#include <stdexcept>
#include <utility>
#include <vector>
#include <cstdint>
#include <functional>
#include <torch/torch.h>
#include <format>

class base_registers {
    protected:
        explicit base_registers(std::string type): type(std::move(type)) {}

    public:
        virtual ~base_registers() = default;

        torch::Tensor& operator[](const size_t index) {
            const size_t casted_index = index % registers.size();
            return registers[casted_index];
        }

        torch::Tensor& operator[](const std::floating_point auto index) {
            const size_t casted_index = std::round(std::abs(index));
            return (*this)[casted_index];
        }

        void dump() const {
            for (size_t i = 0; i < registers.size(); ++i) {
                std::cout << type << "[" << i << "]" << " = " << registers[i] << std::endl; // TODO using std::format would be nice
            }
        }

    protected:
        std::vector<torch::Tensor> registers;
        std::string type;
};

class general_purpose_registers: public base_registers {
    public:
        explicit general_purpose_registers(const int32_t count, const torch::Tensor& data): base_registers("GPR") {
            // fetch shape of the input vector
            c10::Device device = data.device();
            const auto input_size = data.sizes();
            std::vector register_size(input_size.begin(), input_size.end());

            // if it's not 1D drop first dimension
            if (input_size.size() > 1) {
                register_size.erase(register_size.begin());
            }

            // initialize registers
            registers.reserve(count);
            for (int index = 0; index < count; index++) {
                registers.push_back(torch::zeros(register_size).to(device));
            }
        }
};

class input_registers: public base_registers  {
    public:
        explicit input_registers(const int32_t count, const torch::Tensor& data): base_registers("IR") {
            registers.reserve(count);

            for (int index = 0; index < count; index++) {
                registers.push_back(data.clone());
            }
        }
};

class output_registers: public base_registers  {
    public:
        explicit output_registers(const int32_t count, const torch::Tensor& data): base_registers("OR") {
            // fetch shape of the input vector
            c10::Device device = data.device();
            const auto input_size = data.sizes();
            std::vector register_size(input_size.begin(), input_size.end());

            // if it's not 1D drop first dimension
            if (input_size.size() > 1) {
                register_size.erase(register_size.begin());
            }

            // initialize registers
            registers.reserve(count);
            for (int index = 0; index < count; index++) {
                registers.push_back(torch::zeros(register_size).to(device));
            }
        }
};

struct status_registers {
    bool condition_flag = false;
};

#endif //REGISTERS_HPP
