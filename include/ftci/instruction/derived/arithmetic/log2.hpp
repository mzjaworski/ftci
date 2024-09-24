#ifndef LOG2_HPP
#define LOG2_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct LOG2: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
