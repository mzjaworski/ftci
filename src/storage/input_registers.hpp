#ifndef INPUT_REGISTERS_HPP
#define INPUT_REGISTERS_HPP

#include "base_registers.hpp"

namespace mz::ftci::storage {

    class input_registers: public base_registers  {
        public:
            explicit input_registers(const int32_t count, const torch::Tensor& data): base_registers("IR") {
                registers.reserve(count);

                for (int index = 0; index < count; index++) {
                    registers.push_back(data.clone());
                }
            }
    };

}

#endif
