#ifndef SOFTPLUS_HPP
#define SOFTPLUS_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SOFTPLUS: public instruction {
        SOFTPLUS(const size_t opcode_budget = 4);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
