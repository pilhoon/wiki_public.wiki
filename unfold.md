manual : https://pytorch.org/docs/stable/tensors.html#torch.Tensor.unfold

예제가 볼만하다(아래가 퍼온것)
```
>>> x = torch.arange(1., 8)
>>> x
tensor([ 1.,  2.,  3.,  4.,  5.,  6.,  7.])
>>> x.unfold(0, 2, 1)
tensor([[ 1.,  2.],
        [ 2.,  3.],
        [ 3.,  4.],
        [ 4.,  5.],
        [ 5.,  6.],
        [ 6.,  7.]])
>>> x.unfold(0, 2, 2)
tensor([[ 1.,  2.],
        [ 3.,  4.],
        [ 5.,  6.]])
```
arg가 세개. 1) 어떤 축을 따라서, 2) 어떤 사이즈의 커널로(무조건1차원), 3) stride몇인지.<br>
3은 그래서 보통 값이 1. 무시해도 좋다.<br>
원래는 모든 패치를 얻어내는 다음 코드를 이해하려다가 한참 걸림
```python
# extract patches
def extract_patches(x, kernel=3, stride=1):
    if kernel != 1:
        x = nn.ZeroPad2d(1)(x)
    x = x.permute(0, 2, 3, 1)
    all_patches = x.unfold(1, kernel, stride).unfold(2, kernel, stride)
    return all_patches
```
(2,3,4,5)를 `permute(0,2,3,1)`하고, `unfold(1,2,1)`, `unfold(2,2,1)`차례로 하면 변화가,
```
(2,3,4,5) → (2,4,5,3) → (2,3,5,3,2) → (2,3,4,3,2,2)
```
가 된다.
