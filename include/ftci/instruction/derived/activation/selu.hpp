#ifndef SELU_HPP
#define SELU_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SELU: public instruction {
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
