#ifndef OUTPUT_REGISTERS_HPP
#define OUTPUT_REGISTERS_HPP

#include "base_registers.hpp"

namespace mz::ftci::storage {

    class output_registers: public base_registers  {
        public:
            explicit output_registers(const int32_t count, const torch::Tensor& data);
    };

}

#endif
