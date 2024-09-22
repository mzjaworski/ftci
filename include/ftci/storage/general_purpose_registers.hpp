#ifndef GENERAL_PURPOSE_REGISTERS_HPP
#define GENERAL_PURPOSE_REGISTERS_HPP

#include "base_registers.hpp"

namespace mz::ftci::storage {

    class general_purpose_registers: public base_registers {
        public:
            explicit general_purpose_registers(const int32_t count, const torch::Tensor& data);
    };

}

#endif
