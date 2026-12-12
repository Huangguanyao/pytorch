# torch.distributions.bernoulli.Bernoulli.log_prob

**Call form:** `distribution.log_prob(value)`

Returns the log probability of each observed binary outcome under a Bernoulli distribution.

**Distribution parameters:**

- `probs` (`Tensor` or number): probability of outcome `1`, between `0` and `1`.
- `logits` (`Tensor` or number): unconstrained log odds for outcome `1`.

Provide exactly one of `probs` or `logits` when constructing the distribution.

**Method parameter:**

- `value` (`Tensor`): observed outcomes, represented by `0` or `1`. Its shape can broadcast with the distribution batch shape.

**Example:**

```python
import torch
from torch.distributions import Bernoulli

distribution = Bernoulli(probs=torch.tensor([0.25, 0.8]))
observed = torch.tensor([0.0, 1.0])
log_prob = distribution.log_prob(observed)

assert log_prob.shape == observed.shape
print(log_prob)
```

The first result is the log probability of observing `0`; the second is the log probability of observing `1`.
