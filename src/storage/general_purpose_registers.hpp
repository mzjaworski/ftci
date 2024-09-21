#ifndef GENERAL_PURPOSE_REGISTERS_HPP
#define GENERAL_PURPOSE_REGISTERS_HPP

#include "base_registers.hpp"

namespace mz::ftci::storage {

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

}

#endif
