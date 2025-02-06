#ifndef FTCI_DSLINEAROUT_HPP
#define FTCI_DSLINEAROUT_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DSLINEAROUT: public instruction {
        public:
            explicit DSLINEAROUT(const std::size_t max_in_reg = 2, const std::size_t max_out_reg = 2);
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            std::size_t max_in_reg;
            std::size_t max_out_reg;
    };

}

#endif
