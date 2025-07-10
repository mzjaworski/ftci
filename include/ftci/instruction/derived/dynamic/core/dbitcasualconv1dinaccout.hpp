#ifndef FTCI_DBITCASUALCONV1DINACCOUT_HPP
#define FTCI_DBITCASUALCONV1DINACCOUT_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DBITCASUALCONV1DINACCOUT: public instruction {
        public:
            explicit DBITCASUALCONV1DINACCOUT(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2, const std::size_t max_out_reg_2 = 2, const std::size_t max_kernel = 100, const std::size_t max_dilation = 10);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg_1;
            std::size_t max_out_reg_2;
            std::size_t max_kernel;
            std::size_t max_dilation;
            std::size_t stride;
    };

}

#endif
