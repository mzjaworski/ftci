#include "../../../../../include/ftci/instruction/derived/static/neural/casualconv1d.hpp"
#include "../../../../../include/ftci/utils/range.hpp"

mz::ftci::instruction::CASUALCONV1D::CASUALCONV1D(const std::size_t in_reg, const std::size_t out_reg, const std::size_t max_kernel, const std::size_t max_dilation):
    instruction(in_reg + out_reg + 2), in_reg(in_reg), out_reg(out_reg), max_kernel(max_kernel), max_dilation(max_dilation), stride(1) {}

void mz::ftci::instruction::CASUALCONV1D::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    // compute kernel size and dilation
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[1])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    // use this information to shape parameter tensor correctly
    const torch::Tensor memory = ps->_dst.get_data().index({static_cast<long>(ps->stats.get(mz::ftci::interpreter::statistics::type::instructions_executed)), torch::indexing::Slice()});
    const std::size_t weights_end = (in_reg * out_reg * kernel_size);

    // extract weights and parameters of the convolution
    const torch::Tensor weights = memory.slice(0, 0, weights_end).view({static_cast<long>(out_reg), static_cast<long>(in_reg), static_cast<long>(kernel_size)});
    const torch::Tensor bias = memory.slice(0, weights_end, weights_end + out_reg);

    // assemble data tensor
    std::vector<torch::Tensor> data;
    data.reserve(in_reg);

    for (std::size_t i = 0; i < in_reg; ++i)
        data.push_back(ps->_gpr[opcodes[out_reg + i + 2]].get_data());

    torch::Tensor data_tensor = torch::stack(data).unsqueeze_(0);

    // compute convolutions
    data_tensor = torch::nn::functional::pad(data_tensor, torch::nn::functional::PadFuncOptions({static_cast<long>(padding), 0}));
    data_tensor = torch::nn::functional::conv1d(data_tensor, weights, torch::nn::functional::Conv1dFuncOptions().bias(bias).dilation(static_cast<long>(dilation)).stride(static_cast<long>(stride)));
    data_tensor = data_tensor.squeeze_(0);

    // write data back into correct registers
    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[i + 2]].set_data(data_tensor[static_cast<long>(i)]);
}

void mz::ftci::instruction::CASUALCONV1D::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>>> ranges;
    ranges.reserve(in_reg);

    // compute kernel size and dilation
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_kernel + 1), static_cast<std::size_t>(3));
    const std::size_t dilation = std::max(std::min(static_cast<std::size_t>(std::abs(opcodes[1])) % static_cast<std::size_t>(std::floor((kernel_size - 1) / stride)), max_dilation), static_cast<std::size_t>(1));
    const std::size_t padding = (kernel_size - 1) * dilation;

    for (std::size_t i = 0; i < in_reg; ++i)
        ranges.push_back(ps->_gpr[opcodes[out_reg + i + 2]].get_range());

    storage::index_range intersection = mz::ftci::utils::range::intersection(ranges);

    std::vector<int64_t> lower_bound = std::vector<int64_t>(intersection.lb().size(), 0.0);
    std::vector<int64_t> upper_bound = std::vector<int64_t>(intersection.ub().size(), 0.0);
    lower_bound.back() += static_cast<int64_t>(padding);

    intersection = intersection + storage::index_range(lower_bound, upper_bound);

    for (std::size_t i = 0; i < out_reg; ++i)
        ps->_gpr[opcodes[i + 2]].set_range(intersection);
}

void mz::ftci::instruction::CASUALCONV1D::update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const std::size_t kernel_size = std::max(static_cast<std::size_t>(std::abs(opcodes[0])) % (max_kernel + 1), static_cast<std::size_t>(3));

    const std::size_t total_memory = (in_reg * out_reg * kernel_size) + out_reg;

    ps->stats.increment(mz::ftci::interpreter::statistics::type::external_memory_access, static_cast<double>(total_memory));
}

std::size_t mz::ftci::instruction::CASUALCONV1D::memory_budget() const {
    return (in_reg * out_reg * max_kernel) + out_reg;
}