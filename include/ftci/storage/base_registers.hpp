#ifndef BASE_REGISTERS_HPP
#define BASE_REGISTERS_HPP

#include <torch/torch.h>
#include <concepts>
#include <iostream>
#include <string>

namespace mz::ftci::storage {

    class base_registers {
        protected:
            explicit base_registers(std::string type);

        public:
            virtual ~base_registers() = default;

            torch::Tensor& operator[](const size_t index);
            torch::Tensor& operator[](const std::floating_point auto index) {
                const size_t casted_index = std::round(std::abs(index));
                return (*this)[casted_index];
            }

            const std::vector<torch::Tensor>& get_all() const;
            void dump() const;

        protected:
            std::vector<torch::Tensor> registers;
            std::string type;
    };

}

#endif
