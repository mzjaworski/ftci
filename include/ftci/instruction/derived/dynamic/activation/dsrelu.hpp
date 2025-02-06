#ifndef FTCI_DSRELU_HPP
#define FTCI_DSRELU_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DSRELU: public instruction {
        public:
            explicit DSRELU(const std::size_t max_ins = 1);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

        private:
            std::size_t max_ins;
    };

}

#endif
