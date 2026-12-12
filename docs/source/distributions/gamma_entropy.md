# torch.distributions.gamma.Gamma.entropy

**Call form:** `distribution.entropy()`

Returns the entropy of a Gamma distribution for each batch element.

**Distribution parameters:**

- `concentration` (`Tensor` or float): a positive shape parameter.
- `rate` (`Tensor` or float): a positive rate parameter.

The two parameters are broadcast to a common batch shape.

**Example:**

```python
import torch
from torch.distributions import Gamma

distribution = Gamma(
    concentration=torch.tensor([2.0, 3.0]),
    rate=torch.tensor([1.0, 2.0]),
)
entropy = distribution.entropy()

assert entropy.shape == (2,)
print(entropy)
```
