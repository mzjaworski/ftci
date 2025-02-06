#ifndef FTCI_DSTANH_HPP
#define FTCI_DSTANH_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DSTANH: public instruction {
        public:
            explicit DSTANH(const std::size_t max_ins = 1);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

        private:
            std::size_t max_ins;
    };

}

#endif
