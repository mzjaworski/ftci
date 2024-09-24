#ifndef AEQ_HPP
#define AEQ_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct AEQ: public instruction { // All Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
