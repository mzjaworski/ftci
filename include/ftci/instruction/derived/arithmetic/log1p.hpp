#ifndef LOG1P_HPP
#define LOG1P_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct LOG1P: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
