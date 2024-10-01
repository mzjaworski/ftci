#ifndef TANH_HPP
#define TANH_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct TANH: public instruction {
        void adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
