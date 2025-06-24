#ifndef FTCI_DBIRNNIN_HPP
#define FTCI_DBIRNNIN_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DBIRNNIN: public instruction {
        public:
            explicit DBIRNNIN(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg = 2, const std::size_t max_history = 100, const std::size_t max_layers = 3, const std::size_t max_batch_size = 5120);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg;
            std::size_t max_history;
            std::size_t max_layers;
            std::size_t max_batch_size;
    };

}

#endif
