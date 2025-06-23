#ifndef FTCI_DBIMLINEARIN_HPP
#define FTCI_DBIMLINEARIN_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DBIMLINEARIN: public instruction {
        public:
            explicit DBIMLINEARIN(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg = 2);
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg;
    };

}

#endif
