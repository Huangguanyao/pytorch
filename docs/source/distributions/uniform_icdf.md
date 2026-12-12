# torch.distributions.uniform.Uniform.icdf

**Call form:** `distribution.icdf(value)`

Maps cumulative probabilities to quantiles of a uniform distribution. For lower bound `low` and upper bound `high`, the result is `low + value * (high - low)`.

**Distribution parameters:**

- `low` (`Tensor` or float): the lower endpoint.
- `high` (`Tensor` or float): the upper endpoint. Use `high > low` for a nondegenerate interval.

`low` and `high` are broadcast to a common batch shape.

**Method parameter:**

- `value` (`Tensor`): cumulative probability values in `[0, 1]`. Its values align with the distribution batch dimensions through broadcasting.

**Example:**

```python
import torch
from torch.distributions import Uniform

distribution = Uniform(
    low=torch.tensor([0.0, 10.0]),
    high=torch.tensor([2.0, 14.0]),
)
probability = torch.tensor([0.25, 0.75])
quantile = distribution.icdf(probability)

assert quantile.shape == probability.shape
print(quantile)
```
