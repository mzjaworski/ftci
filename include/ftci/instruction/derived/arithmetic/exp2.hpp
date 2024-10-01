#ifndef EXP2_HPP
#define EXP2_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct EXP2: public instruction {
        void adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
