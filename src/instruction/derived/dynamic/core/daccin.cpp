#include "../../../../../include/ftci/instruction/derived/dynamic/core/daccin.hpp"
#include "../../../../../include/ftci/utils/range.hpp"
constexpr std::size_t instruction_size = 3;

mz::ftci::instruction::DACCIN::DACCIN(const std::size_t max_ins): instruction(1 + (max_ins * instruction_size)), max_ins(max_ins) {}

void mz::ftci::instruction::DACCIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];

        // fetch input matrix mapped to the specified index
        const torch::Tensor& input_matrix = ps->_ir[source];
        const auto input_shape = input_matrix.sizes();

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                // compute correct input line
                const auto size = input_shape[0];
                const long input_line = std::round(std::abs(opcodes[1 + (i * instruction_size) + 2]));
                ps->_gpr[destination] = ps->_gpr[destination] + input_matrix[input_line % size];
                break;
            }
            case 1: {
                // just store input matrix in the register
                ps->_gpr[destination] = ps->_gpr[destination] + input_matrix;
                break;
            }
        }
    }
}

void mz::ftci::instruction::DACCIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[1 + (i * instruction_size) + 0];
        const auto source = opcodes[1 + (i * instruction_size) + 1];

        // fetch tensor shape
        const auto input_shape = ps->_ir[source].get_data().sizes();
        mz::ftci::storage::index_range input_range;

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                // drop first dimension
                input_range = mz::ftci::utils::range::squish_front<int64_t>(ps->_ir[source].get_range());
                break;
            }
            case 1: {
                // store input matrix shape in the register
                input_range = ps->_ir[source].get_range();
                break;
            }
        }

        ps->_gpr[destination].set_range(mz::ftci::utils::range::intersection<int64_t>({ps->_gpr[destination].get_range(), input_range}));
    }
}

void mz::ftci::instruction::DACCIN::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t ins_count = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_ins + 1), static_cast<std::size_t>(1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(ins_count));
}
