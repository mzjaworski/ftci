#ifndef MAX_HPP
#define MAX_HPP

#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct MAX: public instruction {
        void adjust_input_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
