#ifndef BASE_REGISTERS_HPP
#define BASE_REGISTERS_HPP

#include <torch/torch.h>
#include <concepts>
#include <iostream>
#include <string>

namespace mz::ftci::storage {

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

            const std::vector<torch::Tensor>& get_all() const {
              return registers;
            }

            void dump() const { // TODO use boost and serialize this properly
                for (size_t i = 0; i < registers.size(); ++i) {
                    std::cout << type << "[" << i << "]" << " = " << registers[i] << std::endl;
                }
            }

        protected:
            std::vector<torch::Tensor> registers;
            std::string type;
    };

}

#endif
