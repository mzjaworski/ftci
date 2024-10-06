#ifndef RRELU_HPP
#define RRELU_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct RRELU: public instruction {
        RRELU(const size_t opcode_budget = 4);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
