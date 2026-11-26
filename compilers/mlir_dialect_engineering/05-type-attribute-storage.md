# Ch 5 — 类型与属性的存储：StorageUniquer 深挖

> **目标**：讲清 `Type`/`Attribute` 为什么可以按指针比较、`get` 为什么总能返回同一个对象、参数（shape/element/layout/encoding）到底存在哪里、`KeyTy`/`hashKey`/`operator==` 三者的契约是什么，以及 `MLIRContext` 析构时这些存储怎么被释放。读完你能为一个自定义类型设计正确的 storage，并说出手写 storage 与 ODS 生成 storage 的差别。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop`（24.0.0git，assertions ON，shared libs）。实验在 `/tmp/mlir-de-w1/cpp/`，用 `clang++` 直接链接 `libMLIRIR.so`，实测通过。
>
> **前置**：Ch 4 已讲清 `Operation` 的所有权与 use-list；本章只关心「值对象」——type 和 attr——的分配与去重。

## 5.1 为什么需要 uniquing

MLIR 的 type 和 attribute 是**不可变值对象**，而且数量巨大：一个中等规模的 IR 里，`i32`、`tensor<2x4xf32>`、`affine_map<(d0,d1)->(d0,d1)>` 会出现在成千上万个 op 上。如果每次 `get` 都新建一个对象：

- 内存会爆炸（每个 type 实例至少几十字节）；
- 相等比较要逐字段递归，不能在热路径上用；
- 以 type 为 key 的 `DenseMap` 无法用指针哈希；
- canonicalization 无法用「指针相同」判断「类型相同」。

uniquing（去重）解决的就是这四件事：**相同内容 → 同一个存储对象 → 指针即身份**。代价是每次 `get` 都要做一次哈希查找，以及一套「key/hash/equality 必须一致」的契约。这套契约出错时的症状不是编译错误，而是「偶尔多分配一个」「偶尔查不到」「跨 DSO 比较失败」——非常难查。

## 5.2 先建立直觉：内容寻址的不可变对象

把 type/attr 想成内容寻址的 blob：

```text
get(ctx, shape={2,4}, elem=f32, encoding=null)
        │
        ├─ 算 key 的 hash
        ├─ 在 context 的 uniquer 里查「同 hash、同 key」的 storage
        │     ├─ 找到 → 直接返回它的句柄（指针相同）
        │     └─ 没找到 → 在 bump allocator 里构造 storage，插入表，返回
        └─ 返回 Type（内部就是 storage 指针）
```

三个直接推论：

1. **uniquing 是 per-context 的**，不是全局的。两个 `MLIRContext` 里的 `tensor<2x4xf32>` 是不同对象。
2. **storage 一旦构造就不再改 key**（显式标注 `IsMutable` 的类型是受控例外，见 5.9 雷 6）。`Type` 没有 `setShape` 这种 API；需要「改」就构造一个新 type。
3. **`Type` 的 `operator==` 就是指针比较**（`Types.h:93`：`return impl == other.impl;`），`Attribute` 同理（`Attributes.h:44`）。

第三点是性能的来源，也是错误的来源：一旦 uniquing 失效（比如跨 context、或者 `DistinctAttr`），指针相等就不再等价于内容相等。

## 5.3 底层机制：TypeID → StorageUniquer → shard → DenseSet

四层结构：

```text
MLIRContext
 ├── StorageUniquer typeUniquer        (MLIRContext.cpp:223)
 └── StorageUniquer attributeUniquer   (MLIRContext.cpp:249)
        │
        └── ParametricStorageUniquer（每个 TypeID 一个）
              ├── Shard[0] { DenseSet<HashedStorage> instances; mutex; }
              ├── Shard[1] ...
              └── destructorFn（非 trivially destructible 时）
```

关键源码：

- `StorageUniquer` 类在 `StorageUniquer.h:82`；`BaseStorage` 在 `:86`（所有 storage 的基类，只保证 8 字节对齐）；`StorageAllocator` 在 `:93`（包一个 `BumpPtrAllocator`）。
- 参数化 `get` 在 `StorageUniquer.h:195`，分四步：

```cpp
auto derivedKey = getKey<Storage>(std::forward<Args>(args)...);
unsigned hashValue = getHash<Storage>(derivedKey);
auto isEqual = [&derivedKey](const BaseStorage *existing) {
  return static_cast<const Storage &>(*existing) == derivedKey;
};
auto ctorFn = [&](StorageAllocator &allocator) {
  return Storage::construct(allocator, std::move(derivedKey));
};
return getParametricStorageTypeImpl(id, hashValue, isEqual, ctorFn);
```

- `getParametricStorageTypeImpl` 在 `StorageUniquer.cpp:546`，转给 `StorageUniquerImpl::getOrCreate`；后者的核心是 `shard.instances.insert_as({key.hashValue}, key)`（`StorageUniquer.cpp:115`）：插入成功才调 `ctorFn()`，否则复用已有 storage。
- `StorageTypeSet` 是 `DenseSet<HashedStorage, StorageKeyInfo>`（`StorageUniquer.cpp:67`）。`HashedStorage` 存 `{hashValue, BaseStorage*}`，所以查找时不需要重新算已有元素的 hash。
- 多线程构建下按 hash 分 8 个 shard，每个 shard 一把读写锁（`ParametricStorageUniquer` 构造函数的 `numShards = 8`，`StorageUniquer.cpp:139-140`）。

注意 `getKey`/`getHash`（`StorageUniquer.h:315-342`）的约定：storage 定义了静态 `getKey(args...)` 就用它，否则直接把构造参数组成 `KeyTy`；有 `hashKey` 就用它，否则用 `DenseMapInfo<KeyTy>`。这解释了两代写法为什么能共存：

- 新写法（ODS 生成）：`using KeyTy = std::tuple<...>;` + `operator==` + `static hashKey`。生成的 `getAsKey()` 是给 `AttrTypeSubElements` 遍历用的（`AttrTypeSubElements.h:518-527`），**不参与 uniquing key 的构造**。
- 老写法（手写 `StringAttrStorage`）：`using KeyTy = std::pair<...>;` + `operator==(const KeyTy&)` + `hashKey`，构造时直接拿 key。

## 5.4 StorageUserBase 与 TypeID：句柄这一侧

`Type`/`Attribute` 本身只有 `impl` 指针。真正的 `get`、`getChecked`、`getTypeID`、`classof` 都在 CRTP 基类 `StorageUserBase`（`StorageUniquerSupport.h:95`）：

```cpp
template <typename ConcreteT, typename BaseT, typename StorageT,
          typename UniquerT, template <typename T> class... Traits>
class StorageUserBase : public BaseT, public Traits<ConcreteT>... {
public:
  static TypeID getTypeID() { return TypeID::get<ConcreteT>(); }   // :105
  template <typename... Args>
  static ConcreteT get(MLIRContext *ctx, Args &&...args) {          // :177
    assert(succeeded(
        ConcreteT::verifyInvariants(getDefaultDiagnosticEmitFn(ctx), args...)));
    return UniquerT::template get<ConcreteT>(ctx, std::forward<Args>(args)...);
  }
  ImplType *getImpl() const { return static_cast<ImplType *>(this->impl); } // :219
};
```

三条重要语义：

1. **`get` 在 assertions ON 构建里先跑 `verifyInvariants`，再 uniquing。** 所以非法参数在 debug 构建不会污染 uniquer；release 构建里这一步被 `assert` 掉，必须自己保证前置条件（或用 `getChecked`，它返回 null 并带诊断）。
2. **`getTypeID` 是每个 concrete class 一个**（`TypeID::get<ConcreteT>()`）。同一个 context 里，`RankedTensorType` 的所有实例共享一个 TypeID；不同 context 之间也共享（TypeID 是编译期/DSO 级的，不是 context 级的）。
3. **cast 靠 TypeID。** `classof` 比较 `val.getTypeID() == getTypeID()`，所以 `dyn_cast` 比字符串名字快且不受重命名影响。

`TypeID` 本身在 `TypeID.h:107`，`operator==` 在 `:118`，`getAsOpaquePointer` 在 `:132`。默认情况下 `TypeID::get<T>()` 走 `FallbackTypeIDResolver`：用 `T` 的名字注册，跨 DSO 时按字符串对齐（`TypeID.h:66-105` 的长注释解释了动机）。如果你在多个共享库里各自实例化同一个模板，指针可能不同，于是同名类型会拿到两个 TypeID、两套 storage——这时必须用宏显式固定：

```cpp
MLIR_DECLARE_EXPLICIT_TYPE_ID(myns::MyType)
MLIR_DEFINE_EXPLICIT_TYPE_ID(myns::MyType)   // 放在一个确定的 TU 里
```

`MLIR_DEFINE_EXPLICIT_TYPE_ID` 在 `TypeID.h:315-324`；强制启用 fallback 的开关是 `MLIR_USE_FALLBACK_TYPE_IDS`（`:311-312`）。这是共享库插件的必修项，不是可选项。

## 5.5 参数怎么存：三个真实 storage

### 5.5.1 `RankedTensorTypeStorage`（ODS 生成）

`BuiltinTypes.td:1170` 定义 `Builtin_RankedTensor`。storage 不是手写在 `BuiltinTypes.cpp`，而是 TableGen 生成到构建目录的 `BuiltinTypes.cpp.inc:368`（下面节选关键部分，`...` 处省略）：

```cpp
struct RankedTensorTypeStorage : public ::mlir::TypeStorage {
  using KeyTy = std::tuple<::llvm::ArrayRef<int64_t>, Type, Attribute>;
  RankedTensorTypeStorage(ArrayRef<int64_t> shape, Type elementType, Attribute encoding)
      : shape(std::move(shape)), elementType(std::move(elementType)), encoding(std::move(encoding)) {}

  KeyTy getAsKey() const { return KeyTy(shape, elementType, encoding); }

  bool operator==(const KeyTy &tblgenKey) const {
    return (shape == std::get<0>(tblgenKey)) &&
           (elementType == std::get<1>(tblgenKey)) &&
           (encoding == std::get<2>(tblgenKey));
  }

  static ::llvm::hash_code hashKey(const KeyTy &tblgenKey) {
    return ::llvm::hash_combine(std::get<0>(tblgenKey), std::get<1>(tblgenKey),
                                std::get<2>(tblgenKey));
  }

  static RankedTensorTypeStorage *construct(TypeStorageAllocator &allocator, KeyTy &&k) {
    auto shape = allocator.copyInto(std::get<0>(k));   // 关键：shape 要拷贝
    ...
  }

  ArrayRef<int64_t> shape;
  Type elementType;
  Attribute encoding;
};
```

三个细节值得记住：

- **`KeyTy` 是三元组**：shape、element type、encoding。三者都参与 hash 和相等，所以 `tensor<2x4xf32>` 与 `tensor<2x4xf32, "my_encoding">` 是不同 type（5.8 实测）。
- **`shape` 必须 `copyInto`**。传进来的 `ArrayRef<int64_t>` 可能指向调用者的栈/临时 vector；storage 活得比它久，必须拷进 bump allocator。`elementType` 和 `encoding` 是句柄（指针），不需要拷贝。
- **`construct` 用 placement new**：`new (allocator.allocate<Storage>()) Storage(...)`。storage 的生命周期由 uniquer 管，不由调用者管。

### 5.5.2 `MemRefTypeStorage`（ODS 生成）

`BuiltinTypes.td:757` 定义 `Builtin_MemRef`，storage 在 `BuiltinTypes.cpp.inc:245`（节选）：

```cpp
using KeyTy = std::tuple<::llvm::ArrayRef<int64_t>, Type,
                         MemRefLayoutAttrInterface, Attribute>;
// shape, elementType, layout, memorySpace
```

多了一个 `layout`、一个 `memorySpace`。这解释了为什么 `memref<2x4xf32>` 和 `memref<2x4xf32, strided<[4, 1]>>` 是两个不同的 type——layout 在 key 里，不是一个「可忽略的装饰」。

### 5.5.3 `StringAttrStorage`（手写）

`StringAttr` 在 `BuiltinAttributes.td:1088` 用 ODS 定义了 attr 本身，但 `let genStorageClass = 0;`（`:1162`）关闭 storage 生成——因为它要自定义 `initialize` 来填 `referencedDialect`。storage 手写在 `mlir/lib/IR/AttributeDetail.h:238`：

```cpp
struct StringAttrStorage : public AttributeStorage {
  using KeyTy = std::pair<StringRef, Type>;
  bool operator==(const KeyTy &key) const {
    return value == key.first && type == key.second;
  }
  static ::llvm::hash_code hashKey(const KeyTy &key) {
    return DenseMapInfo<KeyTy>::getHashValue(key);
  }
  static StringAttrStorage *construct(AttributeStorageAllocator &allocator,
                                      const KeyTy &key) {
    return new (allocator.allocate<StringAttrStorage>())
        StringAttrStorage(allocator.copyInto(key.first), key.second);
  }
  Type type;
  StringRef value;
  Dialect *referencedDialect;
};
```

注意 `referencedDialect` **不在 key 里**：它是 `initialize(MLIRContext*)` 时根据字符串前缀填的派生字段。key 只有 `(value, type)`。这是「key 只放决定身份的东西」的正面例子。

### 5.5.4 一个必须纠正的说法

很多资料（包括本章最初的写作提纲）会说「`BuiltinTypes.cpp` 里的 `RankedTensorType` 参数存储」。在 24.0.0git 的本树里，这个说法不成立：

```bash
grep -rn 'struct RankedTensorTypeStorage' $TREE/mlir | wc -l        # 0
grep -n 'struct RankedTensorTypeStorage' \
  $B/tools/mlir/include/mlir/IR/BuiltinTypes.cpp.inc                  # 368
```

`BuiltinTypes.cpp` 里是**行为**（`BaseMemRefType::getElementType()` 在 `:502`、`getShape()` 在 `:512`、`getMemorySpace()` 在 `:556`），参数存储是**生成物**（`BuiltinTypes.cpp.inc`）。读源码时不要把两者混在一起。

## 5.6 `BaseMemRefType`：一个类，两种 storage

`BaseMemRefType` 是 `MemRefType` 和 `UnrankedMemRefType` 的共同基类（`BuiltinTypes.h:104`）。它自己不持有 storage，而是用 `TypeSwitch` 分派（`BuiltinTypes.cpp:502-506`）：

```cpp
Type BaseMemRefType::getElementType() const {
  return llvm::TypeSwitch<BaseMemRefType, Type>(*this)
      .Case<MemRefType, UnrankedMemRefType>(
          [](auto type) { return type.getElementType(); });
}
```

`hasRank()`（`:508-510`）是 `!isa<UnrankedMemRefType>`；`getShape()`（`:512`）直接 `cast<MemRefType>`——对 unranked 调会 assert；`getMemorySpace()`（`:556`）才又分派一次。于是：

- 在 `BaseMemRefType` 上写代码，能用 `getElementType()`/`getMemorySpace()`，但不能无脑 `getShape()`。
- ranked 和 unranked 是**两个不同的 TypeID、两套 storage**，只是共享一个 C++ 基类。`dyn_cast<MemRefType>` 失败不代表「不是 memref」。
- 这也是 `PtrLikeTypeInterface` 被挂到 `BaseMemRefType` 上的原因：接口需要覆盖两种 memref，而 storage 布局不需要统一。

## 5.7 生命周期：context 拥有 uniquer

`MLIRContext` 的 impl 里有两个 `StorageUniquer` 成员（`MLIRContext.cpp:223`、`:249`）。生命周期是：

1. dialect 加载时，`Dialect::initialize()` 调 `addTypes<...>()` / `addAttributes<...>()`，最终注册到对应的 `StorageUniquer`（`TypeSupport.h:270-292` 的 `TypeUniquer::registerType`）。
2. 第一次 `get` 时，`StorageUniquer::get` 在 bump allocator 里构造 storage，插入 shard 的 `DenseSet`。
3. `MLIRContext` 析构 → `StorageUniquer` 析构 → `ParametricStorageUniquer` 析构 → `destroyShardInstances`（`StorageUniquer.cpp:123-132`）逐个调 `destructorFn`，然后释放 allocator（`StorageUniquer.cpp:150-158`）。

所以：

- **type/attr 的生命周期严格被 context 包住**。context 死了，任何 `Type` 句柄都悬垂。
- **不需要手动 delete**。storage 不是 `new` 出来的普通对象，是 bump allocator + uniquer 管的。
- **析构顺序不保证**：`AttributeStorage`/`TypeStorage` 里如果持有 `Type`/`Attribute` 句柄（例如 `RankedTensorType` 的 `elementType`），句柄的**值**仍可读，但不要在析构函数里解引用/查询其他 storage——同 context 的 storage 销毁顺序没有承诺。好在生成的 storage 基本都是 trivially destructible，根本不会跑析构。

`StorageUniquer` 还有 transient scope（`StorageUniquer.h:250-265`）：`beginTransientScope` 后的分配进临时层，`endTransientScope` 时统一释放。它用于「临时上下文/并行编译」这类场景；普通 pass 不要碰。

## 5.8 动手练习与实测：指针相等到底意味着什么

程序（完整，`/tmp/mlir-de-w1/cpp/uniq2.cpp`）：

```cpp
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;

static void line(const char *label, Type t) {
  llvm::outs() << label << " = " << t << "  storage=" << t.getAsOpaquePointer()
               << "  TypeID=" << t.getTypeID().getAsOpaquePointer() << "\n";
}

int main() {
  MLIRContext ctx;
  ctx.loadDialect<BuiltinDialect>();
  Type f32 = Float32Type::get(&ctx);

  auto t1 = RankedTensorType::get({2, 4}, f32);
  auto t2 = RankedTensorType::get({2, 4}, f32);
  auto t3 = RankedTensorType::get({2, 5}, f32);
  auto t4 = RankedTensorType::get({2, 4}, Float64Type::get(&ctx));
  line("t1", t1); line("t2", t2); line("t3", t3); line("t4", t4);
  llvm::outs() << "t1==t2 " << (t1.getAsOpaquePointer() == t2.getAsOpaquePointer())
               << " t1==t3 " << (t1.getAsOpaquePointer() == t3.getAsOpaquePointer())
               << " t1==t4 " << (t1.getAsOpaquePointer() == t4.getAsOpaquePointer()) << "\n";

  auto layout = StridedLayoutAttr::get(&ctx, 0, {4, 1});
  auto m1 = MemRefType::get({2, 4}, f32);
  auto m2 = MemRefType::get({2, 4}, f32);
  auto m3 = MemRefType::get({2, 4}, f32, layout);
  line("m1", m1); line("m3", m3);
  llvm::outs() << "m1==m2 " << (m1.getAsOpaquePointer() == m2.getAsOpaquePointer())
               << " m1==m3 " << (m1.getAsOpaquePointer() == m3.getAsOpaquePointer()) << "\n";

  MLIRContext ctx2;
  auto t5 = RankedTensorType::get({2, 4}, Float32Type::get(&ctx2));
  line("t5(ctx2)", t5);
  llvm::outs() << "t1==t5 " << (t1.getAsOpaquePointer() == t5.getAsOpaquePointer()) << "\n";

  auto enc = StringAttr::get(&ctx, "my_encoding");
  auto t6 = RankedTensorType::get({2, 4}, f32, enc);
  auto t7 = RankedTensorType::get({2, 4}, f32, enc);
  line("t6(enc)", t6);
  llvm::outs() << "t1==t6 " << (t1.getAsOpaquePointer() == t6.getAsOpaquePointer())
               << " t6==t7 " << (t6.getAsOpaquePointer() == t7.getAsOpaquePointer()) << "\n";

  auto s1 = StringAttr::get(&ctx, "hello");
  auto s2 = StringAttr::get(&ctx, "hello");
  auto d1 = DistinctAttr::create(s1);
  auto d2 = DistinctAttr::create(s1);
  llvm::outs() << "s1==s2 " << (s1.getAsOpaquePointer() == s2.getAsOpaquePointer())
               << " d1==d2 " << (d1.getAsOpaquePointer() == d2.getAsOpaquePointer()) << "\n";
}
```

编译（与 Ch 4 同一套参数）：

```bash
cd /tmp/mlir-de-w1/cpp
B=/home/ubuntu/llvm/builds/pr-ctpop
$B/bin/clang++ -std=c++17 -fno-rtti -I/home/ubuntu/llvm/trees/pr-ctpop/mlir/include \
  -I/home/ubuntu/llvm/trees/pr-ctpop/llvm/include -I$B/include -I$B/tools/mlir/include \
  uniq2.cpp -L$B/lib -lMLIRIR -lMLIRSupport -lLLVMSupport -lLLVMDemangle \
  -Wl,-rpath,$B/lib -o uniq2 && ./uniq2
```

实测输出（地址每次运行会变，相等性/不等性是稳定观察）：

```text
t1 = tensor<2x4xf32>  storage=0x5603659df710  TypeID=0x7fbab5357128
t2 = tensor<2x4xf32>  storage=0x5603659df710  TypeID=0x7fbab5357128
t3 = tensor<2x5xf32>  storage=0x5603659df748  TypeID=0x7fbab5357128
t4 = tensor<2x4xf64>  storage=0x5603659df780  TypeID=0x7fbab5357128
t1==t2 1 t1==t3 0 t1==t4 0
m1 = memref<2x4xf32>  storage=0x5603659df7b8  TypeID=0x7fbab5357140
m3 = memref<2x4xf32, strided<[4, 1]>>  storage=0x5603659df800  TypeID=0x7fbab5357140
m1==m2 1 m1==m3 0
t5(ctx2) = tensor<2x4xf32>  storage=0x5603659fceb0  TypeID=0x7fbab5357128
t1==t5 0
t6(enc) = tensor<2x4xf32, "my_encoding">  storage=0x5603659df848  TypeID=0x7fbab5357128
t1==t6 0 t6==t7 1
s1==s2 1 d1==d2 0
```

**扩展练习**：把程序里的 `encoding` 换成两个不同的 `StringAttr`，再换成同一个 `StringAttr`，验证「encoding 参与 key」；然后把 `t1` 放进 `DenseMap<Type, int>`，分别用 `t2` 和 `t5` 去查——同 context 命中，跨 context 不命中。

六个结论：

1. `t1`/`t2` 同内容 → 同 storage（`0x...710`），`t1==t2` 为 1。
2. `t3`（shape 不同）、`t4`（element 不同）→ 不同 storage。
3. `m1`/`m3` 的差别只在 layout，仍然不同 storage：layout 在 key 里。
4. `t5` 是另一个 context 的同内容 type，storage 不同、TypeID 相同：**uniquing 是 per-context**。
5. `t6`/`t7` 带同一个 encoding → 同 storage；`t1`/`t6` 只差 encoding → 不同 storage。
6. `s1`/`s2` 同内容 → 同 storage；`d1`/`d2` 是两次 `DistinctAttr::create` → 不同 storage，即使都引用 `s1`。

## 5.9 踩雷集锦

### 雷 1：跨 context 比较 type 指针

```text
t1==t5 0        # 都是 tensor<2x4xf32>，但 t5 在 ctx2 里
```

后果：把 type 指针塞进全局缓存、或者用 `Type` 做跨 context 的 map key，会得到「明明一样却查不到」。uniquing 的作用域是 `MLIRContext`，不是进程。

### 雷 2：以为 `DistinctAttr` 也会去重

`DistinctAttr` 的设计目的就是「每次 create 都是新身份」（`BuiltinAttributes.h:1015-1030` 的注释；`DistinctAttributeUniquer::get` 在 `AttributeDetail.h` 的注释里写明 "Allocates every time since the address of the storage serves as unique identifier"）。实测 `d1==d2 0`。

后果：用 `DistinctAttr` 做「按内容去重」的缓存 key 永远不命中；反过来，它适合做「需要唯一标识但内容相同」的场合（如并行遍历里的临时标记）。

### 雷 3：把临时 `ArrayRef`/`StringRef` 直接存进 storage

`RankedTensorTypeStorage::construct` 里 `allocator.copyInto(shape)` 不是可选的（`BuiltinTypes.cpp.inc:388`）。如果你手写 storage 时忘了拷贝：

```cpp
// 错误：shape 指向调用者的临时 vector
shape(shape)
```

后果：调用返回后 storage 里的 `ArrayRef` 悬垂；打印 type 或算 hash 时读到垃圾，表现为「偶发 segfault」或「同一个 type 有时相等有时不等」。检查方法：storage 里所有 `ArrayRef`/`StringRef`/`ArrayRef<Type>` 都必须来自 `allocator.copyInto`。

### 雷 4：`hashKey` 与 `operator==` 不一致

契约是：`a == b` 为真 ⇒ `hashKey(a) == hashKey(b)`。反过来不要求（允许碰撞）。如果 `operator==` 比较了某个字段而 `hashKey` 没算它，就会出现「两个相等 key 落到不同 hash 桶」——uniquer 找不到已有实例，于是重复分配；如果你自己用 `DenseMap<Key, ...>`，则表现为「插入两次」。

源码里 ODS 生成的三件套是严格对应的（`RankedTensorTypeStorage` 的 `operator==` 和 `hashKey` 都覆盖 shape/element/encoding），手写时一定要成对检查。

### 雷 5：自定义 type 忘了在 `Dialect::initialize()` 注册

实测（`quant::CalibratedQuantizedType::get` 在不加载 Quant dialect 的 context 上）：

```text
LLVM ERROR: can't create type 'mlir::quant::CalibratedQuantizedType' because storage uniquer isn't initialized: the dialect was likely not loaded, or the type wasn't added with addTypes<...>() in the Dialect::initialize() method.
```

exit code 134。这条错误来自 `TypeSupport.h:226-231`（`getWithTypeID` 的 debug 检查）。后果不是「返回 null」而是**直接 abort**，因为 type 创建失败通常意味着调用方逻辑已经错了。修法：在 dialect 的 `initialize()` 里 `addTypes<...>()`，并确保 `MLIRContext` 加载了该 dialect。

### 雷 6：把「可变字段」放进 uniquing key

`LLVMStructType` 是一个正面样本，也是一个警告。它的 storage（`mlir/lib/Dialect/LLVMIR/IR/TypeDetail.h:61`）把 key 分成两部分：

```cpp
// Key 的注释（TypeDetail.h:63-68）：
// - uniquing part: 名字、是否 literal/identified、literal 的 packed 位
// - mutable part:  identified struct 的 body 指针和大小
```

`Key::operator==`（`:132-140`）对 identified struct **只比较名字**；`hashValue()`（`:117-126`）也只 hash 名字 + flag。body 通过 `setBody` → `Base::mutate`（`LLVMTypes.cpp:520`）写进 mutable 部分，**不改变 uniquing key**。

如果你把 body 放进 `KeyTy` 再 mutate 它，`DenseSet` 里存的 `hashValue` 就过期了：之后用新 key `get` 查不到这个实例（于是又分配一个），用旧 key 也查不到。`StorageUniquer::mutate` 只加锁、不重算 hash（`StorageUniquer.cpp:195-206`），它假设**你 mutating 的字段不属于 key**。

## 5.10 对比与取舍

| 选择 | 选它的时候 | 不选它的时候 | 代价 |
|---|---|---|---|
| 参数化 type（`KeyTy` 含参数） | 参数决定语义（shape、layout、scale） | 参数只是缓存/装饰 | 每种组合一个 storage，`get` 有哈希开销 |
| singleton type（无参数） | 只有一种实例（`index`、`f32`） | 需要携带数据 | 无，但无法表达参数 |
| uniqued attr | 按内容去重、可做 map key | 需要唯一身份 | 每次 `get` 哈希 |
| `DistinctAttr` | 需要「同内容不同身份」 | 需要按内容去重 | 永不命中缓存，内存随 create 增长 |
| 手写 storage | ODS 表达不了（自定义 initialize、复杂 key） | 能用 `AttrOrTypeDef` 生成 | 要自己保证 key/hash/eq/construct 一致 |
| `properties` 而非 attributes | 每 op 固定、要紧凑存储 | 需要通用字典、discardable | 要生成 accessor，bytecode 兼容要自己管（Ch 6） |

## 5.11 自定义 type 的 storage 检查表

设计一个新 type（比如 `qtx.qtensor<shape, storage, scale, zero_point>`）时，逐条过：

1. **身份要素列全了吗？** 决定「两个 type 是否相同」的每个字段都必须在 `KeyTy` 里。qtx 的 `(shape, storageElem, scale, zp)` 四个都要在；少一个就会把 `0.5` 和 `0.25` 当成同一个 type。
2. **派生字段排除了吗？** 能从 key 算出来的（如 `StringAttr::referencedDialect`、`MemRefType` 的 `hasRank`）不要进 key。
3. **hash 与 `operator==` 成对吗？** 对每个 `KeyTy` 元素，两边都要覆盖；`hash_combine` 的顺序不影响正确性，但两边必须用同一组字段。
4. **动态大小的数据拷贝了吗？** `ArrayRef`/`StringRef`/`ArrayRef<Type>` 必须 `allocator.copyInto`；不要存调用者的指针。
5. **`construct` 用 `allocator.allocate<T>()` + placement new 吗？** 不要 `new`，不要 `malloc`。
6. **`verifyInvariants` 覆盖了非法参数吗？** `get` 会先跑它；非法值（负维度、`scale <= 0`、zero_point 越界）必须在这里拒绝。
7. **dialect 里注册了吗？** `addTypes<...>()`；否则第一次 `get` 就 abort（雷 5）。
8. **跨 DSO 吗？** 用 `MLIR_DECLARE_EXPLICIT_TYPE_ID` / `MLIR_DEFINE_EXPLICIT_TYPE_ID` 固定 TypeID。
9. **需要 mutate 吗？** 如果不需要，别加 `TypeTrait::IsMutable`；如果需要，确认被 mutate 的字段不在 `KeyTy` 里（雷 6）。
10. **打印/解析对称吗？** `!qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>` 的 parse 和 print 必须能 round-trip；verifier 拒绝的语法不应该能被打印出来。

## 5.12 本章重点整理

- type/attr 是**内容寻址的不可变值对象**；`operator==` 是指针比较（`Types.h:93`、`Attributes.h:44`）。
- uniquing 的路径是 `TypeID → ParametricStorageUniquer → shard → DenseSet<HashedStorage>`；插入成功才构造，否则复用。
- 参数化 storage 的契约：`KeyTy` 决定身份，`hashKey` 与 `operator==` 必须覆盖同一组字段，`construct` 必须 `copyInto` 动态数据。
- `RankedTensorType` 的 key 是 `(shape, elementType, encoding)`；`MemRefType` 多 `(layout, memorySpace)`——所以 layout/encoding 不同的 type 不相等。
- `BaseMemRefType` 是 ranked/unranked 的共同 C++ 基类，但两者是不同 TypeID、不同 storage；`getShape()` 对 unranked 会 assert。
- uniquing 是 per-context 的；`DistinctAttr` 是 builtin 里最典型的「故意不去重」。
- `mutate` 只能改非 key 字段；`LLVMStructType` 的 body 是 mutable、名字是 key，正是这个规则的样本。
- 忘记 `addTypes` 不是返回 null，而是 `LLVM ERROR` + abort。

## 5.13 自我检核

- [ ] 我能不看源码说出 `StorageUniquer::get` 的四步，以及 `DenseSet` 里存的是什么。
- [ ] 我能解释为什么 `tensor<2x4xf32>` 的两次 `get` 返回同一个指针，而两个 context 的同内容 type 不是。
- [ ] 我能写出一个参数化 type 的 `KeyTy`/`hashKey`/`operator==`/`construct` 四件套，并指出哪里必须 `copyInto`。
- [ ] 我能解释 `memref<2x4xf32>` 与 `memref<2x4xf32, strided<[4,1]>>` 为什么是两个 type。
- [ ] 我能说出 `DistinctAttr` 与普通 attr 的差别，以及它适合/不适合的场景。
- [ ] 我能解释「把 mutable 字段放进 key」会怎样破坏 `DenseSet` 查找。
- [ ] 我能说出 `MLIRContext` 析构时 storage 的销毁顺序，以及为什么不需要手动 delete。

## 5.14 延伸阅读

- **[MLIR Defining Dialects — Type Definitions](https://mlir.llvm.org/docs/DefiningDialects/AttributesAndTypes/)**：ODS 定义 type/attr 的权威文档。读 "Storage" 和 "Parameters" 两节，对照 5.5 的生成 storage。
- **[MLIR LangRef — Builtin Types](https://mlir.llvm.org/docs/Dialects/Builtin/#builtin-types)**：`tensor`/`memref` 的语法与参数语义，配合 5.5.1/5.5.2 的 key 说明。
- **[LLVM Programmer's Manual — BumpPtrAllocator](https://llvm.org/docs/ProgrammersManual.html#bump-the-allocation-pointer)**：`StorageAllocator` 底层，解释为什么 storage 不需要逐个 `free`。
- **[MLIR TypeID 源码注释](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Support/TypeID.h)**：`TypeID.h:60-105` 的长注释是跨 DSO 场景的第一手说明。读它再回看 5.4 的 explicit macro。
- 源码：`mlir/include/mlir/Support/StorageUniquer.h:195`（get）、`mlir/lib/Support/StorageUniquer.cpp:67`（DenseSet）与 `:123`（销毁）、`mlir/lib/Dialect/LLVMIR/IR/TypeDetail.h:61`（mutable key 的正面样本）。

→ 下一章：[Ch 6 — Properties、discardable 属性与 bytecode](./06-properties-and-bytecode.md)
