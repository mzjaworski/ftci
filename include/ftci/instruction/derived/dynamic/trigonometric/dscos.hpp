#ifndef FTCI_DSCOS_HPP
#define FTCI_DSCOS_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DSCOS: public instruction {
        public:
            explicit DSCOS(const std::size_t max_ins = 1);
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

        private:
            std::size_t max_ins;
    };

}

#endif
