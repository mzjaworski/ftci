#include "../../../../../include/ftci/instruction/derived/dynamic/core/dbimcasualconv1din.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::DBIMCASUALCONV1DIN::DBIMCASUALCONV1DIN(const std::size_t max_in_reg_1, const std::size_t max_in_reg_2, const std::size_t max_out_reg, const std::size_t max_kernel, const std::size_t max_dilation):
    instruction(max_in_reg_1 + max_in_reg_2 + max_out_reg + 6), max_in_reg_1(max_in_reg_1), max_in_reg_2(max_in_reg_2), max_out_reg(max_out_reg), max_kernel(max_kernel), max_dilation(max_dilation), stride(1) {}

void mz::ftci::instruction::DBIMCASUALCONV1DIN::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));

    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[3])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[4])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    // use this information to shape parameter tensor correctly
    const torch::Tensor memory = ps->_dst[opcodes[5]];
    const std::size_t weights_end = (in_reg_1 + in_reg_2) * out_reg * kernel_size;

    // extract weights and parameters of the convolution
    const torch::Tensor weights = memory.slice(0, 0, weights_end).view({static_cast<long>(out_reg), static_cast<long>(in_reg_1 + in_reg_2), static_cast<long>(kernel_size)});
    const torch::Tensor bias = memory.slice(0, weights_end, weights_end + out_reg);

    // assemble data tensor
    std::vector<torch::Tensor> data;
    data.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[6 + out_reg + in_reg_2 + i];
        data.push_back(ps->_ir[source]);
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[6 + out_reg + i];
        data.push_back(ps->_gpr[source]);
    }

    torch::Tensor data_tensor = torch::stack(data).unsqueeze_(0);

    // compute convolutions
    data_tensor = torch::nn::functional::pad(data_tensor, torch::nn::functional::PadFuncOptions({static_cast<long>(padding), 0}));
    data_tensor = torch::nn::functional::conv1d(data_tensor, weights, torch::nn::functional::Conv1dFuncOptions().bias(bias).dilation(static_cast<long>(dilation)).stride(static_cast<long>(stride)));
    data_tensor = torch::mish(data_tensor).squeeze_(0);

    // write data back into correct registers
    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[6 + i]].set_data(data_tensor[static_cast<long>(i)]);
}

void mz::ftci::instruction::DBIMCASUALCONV1DIN::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {

    // compute parameters
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[3])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[4])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg_1 + in_reg_2);

    for (std::size_t i = 0; i < in_reg_1; ++i) {
        const auto source = opcodes[6 + out_reg + in_reg_2 + i];
        ranges.push_back(ps->_ir[source].get_range());
    }

    for (std::size_t i = 0; i < in_reg_2; ++i) {
        const auto source = opcodes[6 + out_reg + i];
        ranges.push_back(ps->_gpr[source].get_range());
    }

    const storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(padding);

    for (std::size_t i = 0; i < out_reg; ++i) {
        ps->_gpr[opcodes[6 + i]].set_range(intersection);
    }
}

void mz::ftci::instruction::DBIMCASUALCONV1DIN::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t in_reg_1 = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_in_reg_1 + 1), static_cast<std::size_t>(0));
    const std::size_t in_reg_2 = std::max(static_cast<std::size_t>(std::abs(opcodes[1])) % (max_in_reg_2 + 1), static_cast<std::size_t>(0));
    const std::size_t out_reg = std::max(static_cast<std::size_t>(std::abs(opcodes[2])) % (max_out_reg + 1), static_cast<std::size_t>(1));
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[3])) % (max_kernel + 1), static_cast<std::size_t>(3));

    const std::size_t total_memory = ((in_reg_1 + in_reg_2) * out_reg * kernel_size) + out_reg;

    // early return if there are no input nodes
    if (in_reg_1 + in_reg_2 == 0) return;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::input_register_access, static_cast<double>(in_reg_1));
    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::DBIMCASUALCONV1DIN::memory_budget() const {
    return ((max_in_reg_1 + max_in_reg_2) * max_out_reg * max_kernel) + max_out_reg;
}