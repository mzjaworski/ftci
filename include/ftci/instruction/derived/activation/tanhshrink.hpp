#ifndef TANHSHRINK_HPP
#define TANHSHRINK_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct TANHSHRINK: public instruction {
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
