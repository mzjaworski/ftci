#ifndef FTCI_DSMLINEAR_HPP
#define FTCI_DSMLINEAR_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DSMLINEAR: public instruction {
        public:
            explicit DSMLINEAR(const std::size_t max_in_reg = 2, const std::size_t max_out_reg = 2);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            std::size_t max_in_reg;
            std::size_t max_out_reg;
    };

}

#endif
