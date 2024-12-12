#include "../../../../../include/ftci/instruction/derived/dynamic/core/dlinearin.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::DLINEARIN::DLINEARIN(const std::size_t max_in_reg, const std::size_t max_out_reg):
    instruction((max_in_reg * 2) + max_out_reg + 2), max_in_reg(max_in_reg), max_out_reg(max_out_reg) {}

void mz::ftci::instruction::DLINEARIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t bias_start_offset = in_reg * out_reg;

    const torch::Tensor memory = ps->_dst.get_data().index(at::indexing::TensorIndex{static_cast<long>(ps->stats.get(mz::ftci::interpreter::statistics::type::instructions_executed))});
    const torch::Tensor weight = memory.narrow(0, 0, static_cast<long>(bias_start_offset)).view({static_cast<long>(out_reg), static_cast<long>(in_reg)});
    const torch::Tensor bias = memory.narrow(0, static_cast<long>(bias_start_offset), static_cast<long>(out_reg));

    std::vector<torch::Tensor> data_tensors;
    data_tensors.reserve(in_reg);

    for (std::size_t i = 0; i < in_reg; ++i) {
        const long source = opcodes[2 + out_reg + (i * 2)];
        const long input_line = std::round(std::abs(opcodes[2 + out_reg + (i * 2) + 1]));

        // fetch input matrix mapped to the specified index
        const torch::Tensor& input_matrix = ps->_ir[source];
        const auto input_shape = input_matrix.sizes();

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                data_tensors.push_back(input_matrix[input_line % input_shape[0]]);
                break;
            }
            case 1: {
                data_tensors.push_back(input_matrix);
                break;
            }
        }
    }

    torch::Tensor data = torch::stack(data_tensors).transpose_(0, 1);
    data = torch::nn::functional::linear(data, weight, bias).transpose_(0, 1);

    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[2 + i]].set_data(data[static_cast<long>(i)]);
}

void mz::ftci::instruction::DLINEARIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_out_reg + 1), static_cast<std::size_t>(1));

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg);

    for (std::size_t i = 0; i < in_reg; ++i) {
        const auto source = opcodes[2 + out_reg + (i * 2)];

        // fetch tensor shape
        const auto input_shape = ps->_ir[source].get_data().sizes();

        // handle various possible input shapes of the input register
        switch(input_shape.size()) {
            default: {
                // drop first dimension
                ranges.push_back(mz::ftci::utils::range::squish_front<int64_t>(ps->_ir[source].get_range()));
                break;
            }
            case 1: {
                // store input matrix shape in the register
                ranges.push_back(ps->_ir[source].get_range());
                break;
            }
        }
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    for (std::size_t i = 0; i < out_reg; ++i) {
        const auto destination = opcodes[2 + i];
        ps->_gpr[destination].set_range(intersection);
    }
}

void mz::ftci::instruction::DLINEARIN::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg + 1), static_cast<std::size_t>(1));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_out_reg + 1), static_cast<std::size_t>(1));

    const std::size_t total_memory = (in_reg * out_reg) + out_reg;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::DLINEARIN::memory_budget() const {
    return (max_in_reg * max_out_reg) + max_out_reg;
}
