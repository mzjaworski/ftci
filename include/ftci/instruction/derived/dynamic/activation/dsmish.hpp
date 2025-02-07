#ifndef FTCI_DSMISH_HPP
#define FTCI_DSMISH_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DSMISH: public instruction {
        public:
            explicit DSMISH(const std::size_t max_ins = 1);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

        private:
            std::size_t max_ins;
    };

}

#endif
