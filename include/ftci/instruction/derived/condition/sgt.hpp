#ifndef SGT_HPP
#define SGT_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SGT: public instruction { // Some Greater Than
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
