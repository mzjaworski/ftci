#ifndef ARGMAX_HPP
#define ARGMAX_HPP

#include "../instruction.hpp"

namespace mz::ftci::instruction {

    struct ARGMAX: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
