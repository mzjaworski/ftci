#ifndef AGT_HPP
#define AGT_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct AGT: public instruction { // All Greater Than
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
