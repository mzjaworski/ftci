#ifndef ALT_HPP
#define ALT_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct ALT: public instruction { // All Less Than
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
