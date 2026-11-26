# Ch 12 — Trait、Interface 与 C++ 分派机制

> **目标**：把「这个 op 有没有某个能力」从模糊的继承直觉，变成能读生成代码、能预测运行时路径的硬知识。读完你要能回答：为什么 `Pure` 既像 trait 又让你 `dyn_cast<MemoryEffectOpInterface>` 成功；为什么 `linalg.matmul` 在 tensor 语义下 effect 数是 0、在 memref 语义下是 4；为什么 `ExternalModel` 能不改 op 定义就挂上接口；qtx 的每个 op 该选 trait、interface 还是 external model。

> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt`，LLVM/MLIR `24.0.0git`，assertions ON。实验目录 `/tmp/mlir-de-w4/`。所有「实测」输出都来自这套树与二进制。

## 为什么需要这个

写 op 时最容易犯的错，是把「能力」当成「继承层次」。

`qtx.matmul` 需要同时告诉 CSE「我没有内存副作用」、让 generic 代码问「你的结果类型是什么」、让 tiling 框架问「你的 iteration domain 是什么」、让 bufferization 问「你的 destination operand 是哪个」。调用方只知道通用问题，不知道具体 op 类型。用 C++ 虚基类做，每加一个能力就要改一次类层次；而 MLIR 的 op 类由 ODS 生成，你根本没法手工安排稳定的多继承树。

MLIR 用三种机制拆开这个问题：

- **Trait**：编译期混入。给 op 类加空基类，带来静态方法、`hasTrait<T>()` 常量、可选的 verifier/folder 钩子。没有虚函数，没有运行时表。
- **Interface**：运行时按需分派。op 类挂一个 `Concept*`，调用方 `dyn_cast<SomeInterface>(op)` 查询，查到就走函数指针表，查不到返回 null。
- **ExternalModel**：接口实现不写在 op 定义里，而是在方言加载时通过 `DialectExtension` 挂到已注册的 op 上。适合「核心方言不该依赖上层能力」的场景。

三者混用不会立刻报错，但会在链接期、assertions 构建或下游 pass 里以很难查的方式爆出来。

## 底层机制

### Trait 是编译期混入，不是虚函数

`mlir/include/mlir/IR/OpDefinition.h:1723`：

```cpp
template <typename ConcreteType, template <typename T> class... Traits>
class Op : public OpState, public Traits<ConcreteType>... {
public:
  template <template <typename T> class Trait>
  static constexpr bool hasTrait() {
    return llvm::is_one_of<Trait<ConcreteType>, Traits<ConcreteType>...>::value;
  }
```

三个事实决定后面所有行为：

1. 每个 trait 是模板类，参数是 `ConcreteType`。ODS 的 `SameOperandsAndResultType` 最终是 `OpTrait::SameOperandsAndResultType<AddIOp>` 这样的空基类。
2. 具体 op 类型上的 `hasTrait<Trait>()` 是 `static constexpr`，编译期展开成 `llvm::is_one_of`，没有运行时查找。
3. trait 不能有数据成员。`OpDefinition.h:2153` 有静态断言 `sizeof(ConcreteType) == sizeof(Op)`，`verifyInvariants` 和 `verifyRegionInvariants` 都会触发它。所以 trait 只能带类型级信息，per-op 状态只能放 attributes/properties。

`TraitBase` 是最小骨架，`OpDefinition.h:381`：

```cpp
template <typename ConcreteType, template <typename> class TraitType>
class TraitBase {
protected:
  Operation *getOperation() {
    auto *concrete = static_cast<ConcreteType *>(this);
    return concrete->getOperation();
  }
};
```

它只做 CRTP 回转，没有虚析构、没有成员变量；trait 继承它之后仍是空类。

### `verifyTrait`/`foldTrait` 的编译期分派

trait 不只做标记。`SameOperandsAndResultType`（`OpDefinition.h:1114`）带一个静态 `verifyTrait`：

```cpp
class SameOperandsAndResultType
    : public TraitBase<ConcreteType, SameOperandsAndResultType> {
public:
  static LogicalResult verifyTrait(Operation *op) {
    return impl::verifySameOperandsAndResultType(op);
  }
};
```

`Op::verifyInvariants` 调用 `op_definition_impl::verifyTraits<Traits<ConcreteType>...>(op)`，后者用 `if constexpr` 检测 `verifyTrait`（`OpDefinition.h:1685`）：

```cpp
template <typename T>
LogicalResult verifyTrait(Operation *op) {
  if constexpr (detect_has_verify_trait<T>::value)
    return T::verifyTrait(op);
  else
    return success();
}
```

`foldTraits` 是同一套路（`OpDefinition.h:1646`）。所以加一个带 `verifyTrait` 的 trait，verifier 自动多跑一条检查；没有对应静态方法的 trait 在编译期被替换成 `void` 特化，不增加运行时分支。**这就是「编译期混入」：把一组静态函数拼进同一个调用链，而不是运行时多重继承。**

### `Pure` 不是 trait，是 TraitList

`mlir/include/mlir/Interfaces/SideEffectInterfaces.td:155`：

```tablegen
def Pure : TraitList<[AlwaysSpeculatable, NoMemoryEffect]>;
```

`AlwaysSpeculatable` 又是 `TraitList<[ConditionallySpeculatable, AlwaysSpeculatableImplTrait]>`（145 行），而 `NoMemoryEffect` 是 `MemoryEffects<[]>`（96 行）。`MemoryEffects<[]>` 继承 `SideEffectsTraitBase<MemoryEffectsOpInterface, effects>`（`SideEffectInterfaceBase.td:198`），也就是说它是一个 **OpInterfaceTrait**：既注册 trait，又注册 `MemoryEffectOpInterface` 的 model，静态 effect 列表为空。

生成代码里看到的是 `ArithOps.h.inc:1741`：

```cpp
class AddIOp : public ::mlir::Op<AddIOp, ...
    ::mlir::ConditionallySpeculatable::Trait,
    ::mlir::OpTrait::AlwaysSpeculatableImplTrait,
    ::mlir::MemoryEffectOpInterface::Trait, ...> {
```

没有 `OpTrait::Pure`，也没有 `OpTrait::NoMemoryEffect`。`Pure` 在 ODS 层被展开，`NoMemoryEffect` 在 C++ 层变成 `MemoryEffectOpInterface::Trait`。所以：

- `AddIOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>()` 为真；
- `dyn_cast<MemoryEffectOpInterface>(addiOp)` 也为真，且 `getEffects` 返回空。

**trait 和 interface 不是互斥分类。** 判断一个东西是不是 interface，不要看 ODS 关键字，要看它是否注册 `getInterfaceID()`、是否往 `InterfaceMap` 插 `Concept`。

### Interface 的 Concept/Model 机制

核心在 `mlir/include/mlir/Support/InterfaceSupport.h:68` 的 `detail::Interface`。一个接口对象内部只有一个指针：

```cpp
template <typename ConcreteType, typename ValueT, typename Traits,
          typename BaseType,
          template <typename, template <typename> class> class BaseTrait>
class Interface : public BaseType {
public:
  using Concept = typename Traits::Concept;
  template <typename T>
  using Model = typename Traits::template Model<T>;
private:
  Concept *conceptImpl;
};
```

`Concept` 是函数指针表，`Model<ConcreteOp>` 是填充实现。以 `DestinationStyleOpInterface` 为例（`DestinationStyleOpInterface.h.inc:94`）：

```cpp
struct DestinationStyleOpInterfaceInterfaceTraits {
  struct Concept {
    ::mlir::MutableOperandRange (*getDpsInitsMutable)(
        const Concept *impl, ::mlir::Operation *);
  };
  template<typename ConcreteOp>
  class Model : public Concept {
  public:
    using GeneratedModel = Model;
    constexpr Model() : Concept{getDpsInitsMutable} {}
    static inline ::mlir::MutableOperandRange getDpsInitsMutable(
        const Concept *impl, ::mlir::Operation *tablegen_opaque_val);
  };
```

实现（`DestinationStyleOpInterface.h.inc:424`）：

```cpp
template<typename ConcreteOp>
::mlir::MutableOperandRange
detail::DestinationStyleOpInterfaceInterfaceTraits::Model<ConcreteOp>::
    getDpsInitsMutable(const Concept *impl, ::mlir::Operation *tablegen_opaque_val) {
  return (llvm::cast<ConcreteOp>(tablegen_opaque_val)).getDpsInitsMutable();
}
```

调用链：

```text
interfaceObj.getDpsInitsMutable()
  -> getImpl()->getDpsInitsMutable(getImpl(), getOperation())
  -> Concept 函数指针
  -> Model<ConcreteOp>::getDpsInitsMutable
  -> cast<ConcreteOp>(Operation*).getDpsInitsMutable()
```

`cast<ConcreteOp>` 安全，因为这张 model 只挂在 `ConcreteOp` 的注册信息上。

### InterfaceMap：每个 op 类一张表

`Op` 注册时构造 `InterfaceMap`（`OpDefinition.h:1948`）：

```cpp
static detail::InterfaceMap getInterfaceMap() {
  return detail::InterfaceMap::template get<Traits<ConcreteType>...>();
}
```

`InterfaceMap::get` 只对提供 `getInterfaceID()` 的类型插入 model（`InterfaceSupport.h:183`），插入 `new InterfaceModel()`（248 行），表按 `TypeID` 排序，查找用 `lower_bound`（261 行）。

关键不变量：

- 表属于 op 类（`RegisteredOperationName`），不属于单个 `Operation`。一万个 `qtx.matmul` 共享同一个 `Concept`。
- model 不能存 per-op 状态；回调每次接收 `Operation *`，需要状态就从 attributes/properties 读。
- 插入发生在 op 注册或 external model attach 时，之后只读。

### `getInterfaceFor` 的运行时路径

`dyn_cast<DestinationStyleOpInterface>(op)` 走 `Interface::classof`（`InterfaceSupport.h:126`）：

```cpp
static bool classof(ValueT t) { return ConcreteType::getInterfaceFor(t); }
```

`OpInterface::getInterfaceFor` 在 `OpDefinition.h:2179`：

```cpp
static typename InterfaceBase::Concept *getInterfaceFor(Operation *op) {
  OperationName name = op->getName();
#ifndef NDEBUG
  if (Dialect *dialect = name.getDialect())
    dialect_extension_detail::handleUseOfUndefinedPromisedInterface(
        *dialect, name.getTypeID(), ConcreteType::getInterfaceID(),
        llvm::getTypeName<ConcreteType>());
#endif
  if (std::optional<RegisteredOperationName> rInfo = name.getRegisteredInfo()) {
    if (auto *opIface = rInfo->getInterface<ConcreteType>())
      return opIface;
    return rInfo->getDialect().getRegisteredInterfaceForOp<ConcreteType>(
        op->getName());
  }
  if (Dialect *dialect = name.getDialect())
    return dialect->getRegisteredInterfaceForOp<ConcreteType>(name);
  return nullptr;
}
```

四个要点：

1. 先查 op 注册信息的 `InterfaceMap`；trait 携带的 model、external model 都在这。
2. 再退回方言的 `getRegisteredInterfaceForOp`。它默认返回 `nullptr`（`Dialect.h:180`），树内没有 override，是留给方言按 op 名提供实现的扩展点。
3. 未注册 op 没有 `InterfaceMap` 可查，只能走方言 fallback；默认实现返回 null。
4. `#ifndef NDEBUG` 下的 promised-interface 检查：方言声明「以后会实现」但没实现时，`dyn_cast` 本身就会 abort。

### ExternalModel：把实现从 op 定义里拿出来

生成形式（`DestinationStyleOpInterface.h.inc:115`）：

```cpp
template<typename ConcreteModel, typename ConcreteOp>
class ExternalModel : public FallbackModel<ConcreteModel> {
public:
  using ConcreteEntity = ConcreteOp;
};
```

`FallbackModel` 的回调不 cast 到 op，而是把 `impl` 当 `ConcreteModel *` 调 model 自己的方法（`DestinationStyleOpInterface.h.inc:428`）。写法：

```cpp
struct MyModel : public SomeInterface::ExternalModel<MyModel, SomeOp> {
  // 实现接口方法
};
void registerMyModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, SomeDialect *) {
    SomeOp::attachInterface<MyModel>(*ctx);
  });
}
```

`attachInterface` 在 `OpDefinition.h:1790`：先 `RegisteredOperationName::lookup`，找不到就 `report_fatal_error("Attempting to attach an interface to an unregistered operation ...")`；然后 `checkInterfaceTarget<Models>()` 用 `ConcreteEntity` 做静态断言（1940 行），确保 model 挂对 op 类型。

真实例子：`mlir/lib/Dialect/GPU/IR/ValueBoundsOpInterfaceImpl.cpp:115` 注册 `ValueBoundsOpInterface`，模式就是 `registry.addExtension` + `X::attachInterface<...>`。

**ExternalModel 的本质**：没有绕过 `InterfaceMap`，只是把「往 `InterfaceMap` 插 model」从 op 定义搬到方言 extension。调用方看到的路径完全一样。

### `DeclareOpInterfaceMethods` 到底生成了什么

两种写法：

```tablegen
def MyOp : Op<..., [DestinationStyleOpInterface]> { ... }
def MyOp : Op<..., [DeclareOpInterfaceMethods<DestinationStyleOpInterface>]> { ... }
```

`DeclareOpInterfaceMethods` 定义在 `mlir/include/mlir/IR/Interfaces.td:192`，它继承 `DeclareInterfaceMethods<overridenMethods>`，后者带 `alwaysOverriddenMethods`（170 行）：要求生成器把接口方法的**声明**写进 op 类，包括那些有默认实现、但你列进 `overridenMethods` 的方法。

效果：

- 普通接口 trait：有默认实现的方法从 `Trait` 基类继承，不需要你写；没有默认实现的方法仍要写，漏写往往链接期才报。
- `DeclareOpInterfaceMethods<I>`：生成器在 op 类里声明所有需要实现的方法，漏写就是编译/链接期错误，位置更靠近 op 定义。
- `DeclareOpInterfaceMethods<I, ["methodWithDefault"]>`：连有默认实现的方法也强制 override。

`linalg` 的选择是直接把 `DestinationStyleOpInterface` 放进 trait 列表（`LinalgStructuredOps.td:34`），再在 `extraClassDeclaration` 手写 `getDpsInitsMutable`（289 行）。因为所有 structured op 共享一个基类，手写一次比每个 op 生成声明更短。qtx 的 op 数量少，建议用 `DeclareOpInterfaceMethods`，让漏实现更早暴露。

### 接口继承与默认实现

`PartialReductionOpInterface` 继承 `TilingInterface`（`TilingInterface.td:510`）：

```tablegen
def PartialReductionOpInterface :
    OpInterface<"PartialReductionOpInterface", [TilingInterface]> {
```

生成的 `Concept` 里多一个基接口指针（`TilingInterface.h.inc:477`）：

```cpp
const ::mlir::TilingInterface::Concept *implTilingInterface = nullptr;
void initializeInterfaceConcept(::mlir::detail::InterfaceMap &interfaceMap) {
  implTilingInterface = interfaceMap.lookup<::mlir::TilingInterface>();
  assert(implTilingInterface && "... expected its base interface ... to be registered");
}
```

`InterfaceMap::insertModel` 插入后会调用 `initializeInterfaceConcept`（`InterfaceSupport.h:246`）。所以实现派生接口时，同一个 `InterfaceMap` 里必须有基接口 model，否则 assertions 构建在注册阶段 abort。调用方可以独立 `dyn_cast<TilingInterface>`，不需要先拿派生接口。

接口继承不是 C++ 虚继承，而是 **Concept 里存基接口 Concept 指针**。默认实现则在 `InterfaceMethod` 的 `defaultImplementation`（`Interfaces.td:59`）：生成器把默认体写进 `Trait` 类，例如 `CallInterfaces.h.inc:448` 的 `getForwardedResults()`。op 不实现也能调用，因为具体 op 类继承了 `CallOpInterface::Trait<ConcreteOp>`。

## 实测：同一个 matmul，两种 effect；同一个 addi，两种注册

### 实验一：接口查询与 effect 数

程序在 `/tmp/mlir-de-w4/probe/probe.cpp`，用 out-of-tree CMake 链接 `libMLIR*.so`。核心：

```cpp
DialectRegistry registry;
registry.insert<arith::ArithDialect, func::FuncDialect, linalg::LinalgDialect>();
MLIRContext ctx(registry);
auto module = parseSourceString<ModuleOp>(src, &ctx);
module->walk([&](Operation *op) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(op);
  auto mem = dyn_cast<MemoryEffectOpInterface>(op);
  SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>> effects;
  if (mem) mem.getEffects(effects);
});
```

构建：

```bash
cd /tmp/mlir-de-w4
cmake -S probe -B probe-build -G Ninja \
  -DMLIR_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/mlir \
  -DLLVM_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C probe-build
```

实测输出（tensor 版，节选；完整在 `/tmp/mlir-de-w4/probe-noext.txt`）：

```text
arith.addi
  DestinationStyleOpInterface: no
  MemoryEffectOpInterface:    yes (effects=0)
  AlwaysSpeculatable trait:   yes
  RecursiveMemoryEffects:     no
linalg.matmul
  DestinationStyleOpInterface: yes (inits=1)
  MemoryEffectOpInterface:    yes (effects=0)
  AlwaysSpeculatable trait:   no
  RecursiveMemoryEffects:     yes
```

第二个函数把 operand 换成 memref 后：

```text
linalg.matmul
  DestinationStyleOpInterface: yes (inits=1)
  MemoryEffectOpInterface:    yes (effects=4)
  AlwaysSpeculatable trait:   no
  RecursiveMemoryEffects:     yes
```

解释：

- `arith.addi` 的 `MemoryEffectOpInterface` 来自 `Pure` 里的 `NoMemoryEffect`，effect 数 0；它是叶子 op，所以 `RecursiveMemoryEffects` 为假。`func.func` 则完全没有这个接口（实测输出 `no`）。
- `linalg.matmul` 的接口来自 `DeclareOpInterfaceMethods<MemoryEffectsOpInterface>`（`LinalgStructuredOps.td:34`），effect 数取决于运行时 `getEffects` 里的 `hasPureTensorSemantics()` 判断（`LinalgOps.cpp:4306`）。tensor 语义 0 个，memref 语义 4 个（两个输入各一个 Read，输出一个 Read + 一个 Write）。

同一个 op 名，接口查询结果相同，effect 数不同。这说明 **interface 是运行时行为，不是静态标签**。

### 实验二：trait 与 interface 在文本 IR 里不可见

```bash
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$BIN/mlir-opt /tmp/mlir-de-w4/p12-interface.mlir --mlir-print-op-generic
```

实测输出（节选）：

```text
%0 = "linalg.matmul"(%arg0, %arg1, %arg2) <{indexing_maps = [#map, #map1, #map2], operandSegmentSizes = array<i32: 2, 1>}> ({
^bb0(%arg3: f32, %arg4: f32, %arg5: f32):
  %4 = "arith.mulf"(%arg3, %arg4) <{fastmath = #arith.fastmath<none>}> : (f32, f32) -> f32
  "linalg.yield"(%5) : (f32) -> ()
})
```

没有 `trait`、没有 `interface`、没有 `Pure`。这些信息全部来自注册时的 C++ 元数据。所以：不能靠打印出来的 IR 判断 op 有没有接口；反序列化时能力由当前进程的注册集合决定，不由文件内容决定。

### 实验三：ExternalModel 的注册时机

同一个 probe，registry 只注册 `arith`/`func`/`linalg`，不注册 extension。`arith.addi` 输出：

```text
ValueBoundsOpInterface:     no
```

再调用 `arith::registerValueBoundsOpInterfaceExternalModels(registry)` 建 context，输出：

```text
ValueBoundsOpInterface:     yes
```

注册代码在 `mlir/lib/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.cpp`，模式是 `registry.addExtension(+[](MLIRContext *ctx, ArithDialect *dialect) { AddIOp::attachInterface<...>(*ctx); })`。第二个参数 `ArithDialect *` 表示 extension 只在 `arith` 加载时应用。

### 实验四：promised interface 未实现时的真实报错

`arith` 在 `ArithDialect.cpp:56` 声明了一批 promised interface：

```cpp
declarePromisedInterfaces<ValueBoundsOpInterface, ConstantOp, ExtSIOp, AddIOp,
                          SubIOp, MulIOp, SelectOp, FloorDivSIOp, ...>();
```

只注册方言、不注册 external model，在 assertions 构建里执行 `cast<ValueBoundsOpInterface>(addiOp)`，实测：

```text
LLVM ERROR: checking for an interface (`mlir::ValueBoundsOpInterface`) that was promised by dialect 'arith' but never implemented. This is generally an indication that the dialect extension implementing the interface was never registered.
```

退出码 134（abort）。同一份代码在 `-DNDEBUG` 的 release probe 里，`cast` 会“成功”返回 concept 为空的接口对象；接着调用方法就是空指针解引用。这个差异由 `getInterfaceFor` 里的 `#ifndef NDEBUG` 直接决定。

## 踩雷集锦

### 1. 用 `registerAllDialects` 做最小复现，永远复现不了 external model 缺失

`registerAllDialects` 不只注册方言。`mlir/lib/RegisterAllDialects.cpp:164` 开始，它把树内所有 external model 一起注册了：

```cpp
// Register all external models.
affine::registerValueBoundsOpInterfaceExternalModels(registry);
arith::registerBufferDeallocationOpInterfaceExternalModels(registry);
arith::registerBufferizableOpInterfaceExternalModels(registry);
arith::registerValueBoundsOpInterfaceExternalModels(registry);
```

所以你在 `mlir-opt` 里测「没注册 extension 会怎样」，永远不会触发。本章实验能复现，是因为 probe 只 `insert` 了三个方言。**写最小复现时显式列方言与 extension，不要图省事调用 `registerAllDialects`。**

### 2. 看到 `Pure` 就以为「没有接口」

`Pure` 展开后注册 `MemoryEffectOpInterface`。这两行都为真：

```cpp
addiOp->hasTrait<OpTrait::AlwaysSpeculatableImplTrait>();
dyn_cast<MemoryEffectOpInterface>(addiOp) != nullptr;
```

generic 代码用 `dyn_cast<MemoryEffectOpInterface>` 判断「是否声明了副作用」，`Pure` op 会返回 effect 列表为空的接口，而不是 null。这是对的，但和「没有接口」是两件事。要区分「没有声明」和「声明了没有副作用」，只能看 `dyn_cast` 是否为 null。

### 3. `cast<Interface>` 不是 `dyn_cast` 的安全替代

`cast` 走接口构造函数，不检查 `classof`。assertions 构建里，`assert((!t || conceptImpl) && "expected value to provide interface instance")` 会 abort；`NDEBUG` 构建里 assert 被编译掉，你拿到 `conceptImpl == nullptr` 的接口对象，随后调用方法就是空指针解引用。

本章实验四的 promised-interface 报错是更早、更友好的一种 abort；没有 declare promise 时，看到的就是普通的 `expected value to provide interface instance`。**规则**：不确定时用 `dyn_cast`；只有协议上已保证（比如 verifier 刚检查过）才用 `cast`。

### 4. 把 `RecursiveMemoryEffects` 当成 `Pure` 的替代品

`RecursiveMemoryEffects` 是 `NativeOpTrait<"HasRecursiveMemoryEffects">`（`SideEffectInterfaces.td:100`），只表示「副作用由 region 里的 op 递归决定」，不表示「没有副作用」。`linalg.matmul` 同时有 `MemoryEffectOpInterface` 和 `RecursiveMemoryEffects`：前者提供自己的 effect 计算，后者让框架继续分析 region。

给有 region 的 op 加 `Pure`，等于告诉框架「整个 op 永远可 speculation、且没有内存副作用」，region 里的写操作会被忽略。这类错误 verifier 不报，只会在 CSE/hoist 后表现为错误结果。**有 region 的 op 不要用 `Pure` 偷懒。**

### 5. 在 `initialize()` 里加载方言

`Dialect::initialize()` 的职责是「注册本方言的 op/type/attr」，不是「加载别的方言」。生成的 dialect 构造函数会先加载 `dependentDialects`，再调用 `initialize()`（`LinalgOpsDialect.cpp.inc:20-25`）。在 `initialize()` 里 `getOrLoadDialect`，会把方言构造变成递归加载；单线程解析可能侥幸工作，一旦 pass manager 在多线程上下文里触发懒加载，`MLIRContext.cpp:513` 会 fatal：

```text
Loading a dialect (...) while in a multi-threaded execution context (maybe the PassManager): this can indicate a missing `dependentDialects` in a pass for example.
```

方言级依赖写 ODS 的 `dependentDialects`（第 13 章），pass 级依赖写 `getDependentDialects`。

### 6. 在 `NDEBUG` 下开发，promised interface 永远不报

`handleUseOfUndefinedPromisedInterface` 整个调用在 `#ifndef NDEBUG` 里（`OpDefinition.h:2182`）。release 构建不检查 promise，`dyn_cast` 静默返回 false，pass 静默不做优化。这类 bug 在 CI 的 assertions 构建里才暴露。**方言/接口开发始终用 assertions 构建；release 只用于性能测试。**

## 对比与取舍

### Trait vs Interface vs ExternalModel

| 维度 | Trait | Interface（op 定义内） | ExternalModel |
|---|---|---|---|
| 解决的问题 | 静态属性、结构约束、默认 fold/verify | 运行时可查询的能力 | 不修改 op 定义地追加能力 |
| 分派时机 | 编译期（`hasTrait` 是 constexpr） | 运行时（`Concept*` 函数指针） | 运行时，但注册发生在方言加载时 |
| 是否改变 op 类布局 | 增加空基类，不增加 `sizeof` | 增加一个 `InterfaceMap` 条目 | 与 interface 相同，实现代码在别处 |
| 是否需要改 ODS | 是 | 是（trait 列表加接口） | 否（extension 里 attach） |
| 适合放什么 | `Pure`、`SameOperandsAndResultType`、`ConstantLike` | `InferTypeOpInterface`、`DestinationStyleOpInterface`、`TilingInterface` | `BufferizableOpInterface`、`ValueBoundsOpInterface` |
| 典型失败模式 | 有状态 trait（编译期断言） | 漏实现无默认方法（链接期） | extension 没注册（debug abort / release 静默） |

### qtx 每个 op 该选什么

| qtx 实体 | 必选 trait | 接口 | 明确不选 | 理由 |
|---|---|---|---|---|
| `qtx.quantize` | `Pure` | 无 | `InferTypeOpInterface`、DPS | 结果 qparams 不在 operand 里；没有 outs operand |
| `qtx.dequantize` | `Pure` | `DeclareOpInterfaceMethods<InferTypeOpInterface>` | DPS | 结果 shape 由 operand 推出，元素类型固定 f32 |
| `qtx.constant` | `Pure`、`ConstantLike` | 无 | `InferTypeOpInterface` | 零 operand、单 result，正好匹配 `ConstantLike` |
| `qtx.add` | `Pure`、`SameOperandsAndResultType` | `DeclareOpInterfaceMethods<InferTypeOpInterface>` | DPS | 三个类型必须完全相同；结果类型 = lhs |
| `qtx.requantize` | `Pure` | 无 | `InferTypeOpInterface` | 目标 qparams 不在 operand 里 |
| `qtx.matmul` | `Pure` | `DeclareOpInterfaceMethods<InferTypeOpInterface>` | DPS、`SameOperandsAndResultType` | 结果 shape/scale 可推出；三个类型不同 |
| `!qtx.qtensor` | 无 | 无（v0.1） | `ShapedType` | 它是值类型，不是内存类型；硬套会引入 layout/stride |

`qtx.matmul` 的 DPS：spec 里是 `%c = qtx.matmul %a, %b`，没有 `outs` operand。DPS 的核心不变量是「init operand 与 result 一一对应、类型相同」（`DestinationStyleOpInterface.td`）。qtx 的 result 是新值，不是对 init 的写入，所以不该实现 DPS。降级到 `linalg.matmul` 时，DPS 语义由 linalg op 承担。

External model 在 qtx 里的正确用法：v0.2 如果要加 `BufferizableOpInterface` 或 `TilingInterface`，放在 `lib/Interfaces/QtxBufferizable.cpp`，用 `registry.addExtension` 注册，不要写进 `QtxOps.td`。这样 `qtx-opt` 的核心依赖不引入 bufferization 库。spec 说 v0.1 不实现 bufferization，正好用这个边界教学。

## 动手练习

1. **预测再验证**：在 probe 里增加 `ConditionallySpeculatable` 查询，先写下 `arith.addi`、`linalg.matmul`（tensor）、`func.func` 的预期，再运行。提示：`Pure` 包含 `AlwaysSpeculatable`，后者包含 `ConditionallySpeculatable`。
2. **观察 effect 组成**：把 `effects.size()` 改成按 `MemoryEffects::Read`/`Write` 分类打印，验证 memref matmul 的 4 个 effect 是「2 读输入 + 1 读输出 + 1 写输出」。
3. **写最小 external model**：给 `arith.addi` 定义一个只有 `printName()` 方法的玩具接口，用 `attachInterface` 挂上；分别在方言加载前/后 attach，观察 `report_fatal_error`。
4. **制造 promised interface 失败**：去掉 probe 的 `ext` 分支，用 `probe-debug` 跑 `cast`，记录完整报错；再用 `probe-build`（NDEBUG）跑同一分支，解释为什么它“成功”了。
5. **读生成代码**：在 `builds/pr-ctpop/tools/mlir/include/mlir/Dialect/Arith/IR/ArithOps.h.inc` 找到 `AddIOp` 的基类列表，标出哪些来自 `Pure`、哪些来自 `SameOperandsAndResultType`、哪些来自 `InferTypeOpInterface`。

## 本章重点整理

- `Op` 用 `public Traits<ConcreteType>...` 做编译期混入；trait 是空基类，不能有数据成员，`sizeof(Op)` 不变。
- 具体 op 类型上的 `hasTrait<T>()` 是 `static constexpr`；`Operation *` 上的同名 API 是基于 `TypeID` 的运行时查询，两者不是一回事。
- `Pure` 是 `TraitList`，展开后包含 `NoMemoryEffect`；`NoMemoryEffect` 是 `MemoryEffects<[]>`，会注册 `MemoryEffectOpInterface`。trait 可以携带 interface。
- Interface 对象只持有一个 `Concept *`；`Concept` 是函数指针表；`Model<ConcreteOp>` 把 `Operation *` cast 回具体 op。
- `InterfaceMap` 属于 op 类，不属于 op 实例；model 不能存 per-op 状态。
- `getInterfaceFor` 先查 `InterfaceMap`，再退回方言的 `getRegisteredInterfaceForOp`；未注册 op 没有 `InterfaceMap`，只能走方言 fallback（默认 null）。
- `ExternalModel` 通过 `FallbackModel` 把回调打到 model 对象自身；attach 必须在 op 注册后，由 `DialectExtension` 保证。
- `DeclareOpInterfaceMethods` 生成方法声明，让漏实现更早暴露；普通接口 trait 只继承默认实现。
- 接口继承在生成的 `Concept` 里存基接口 Concept 指针，并在 `initializeInterfaceConcept` 里断言基接口已注册。
- 文本 IR 不携带 trait/interface 信息；能力由当前进程的注册集合决定。

## 自我检核

- [ ] 我能解释为什么 `sizeof(AddIOp) == sizeof(Operation *)`，以及哪一行代码在强制这件事。
- [ ] 我能不查资料写出 `Pure` 展开后的两个 trait，并说明哪一个注册了 interface。
- [ ] 我能画出 `dyn_cast<DestinationStyleOpInterface>(op)` 的完整调用链，包括 `classof`、`getInterfaceFor`、`InterfaceMap::lookup`。
- [ ] 我能解释为什么 `linalg.matmul` 在 tensor 和 memref 下 effect 数不同，而 op 名相同。
- [ ] 我能说出 `ExternalModel` 和普通接口 trait 在 `InterfaceMap` 里的插入时机差异。
- [ ] 我能解释 `DeclareOpInterfaceMethods` 和直接写接口 trait 的差别，并说出各自适合的场景。
- [ ] 我知道 `cast<Interface>` 在 NDEBUG 下为什么不安全，以及应该用什么替代。
- [ ] 我能给 qtx 的 6 个 op 各选一套 trait/interface，并说明为什么不选 DPS。

## 延伸阅读

- **[MLIR Interfaces](https://mlir.llvm.org/docs/Interfaces/)**：官方接口文档，先读 “Op Interface” 与 “External Models” 两节，再回来看 `InterfaceSupport.h`。它讲意图，本章讲生成代码与运行时路径。
- **[MLIR Defining Dialects: Operations](https://mlir.llvm.org/docs/DefiningDialects/Operations/)**：ODS 里 trait/interface 的写法与 `DeclareOpInterfaceMethods` 的语义。
- **`mlir/include/mlir/Support/InterfaceSupport.h`**：`detail::Interface`、`InterfaceMap`、`Trait` 的权威定义。重点读 68–140 行和 147–270 行。
- **`mlir/include/mlir/IR/OpDefinition.h`**：`OpTrait`（327 行起）、`Op`（1723 行）、`OpInterface`（2166 行）。重点读 `hasTrait`、`verifyTraits`、`getInterfaceMap`、`getInterfaceFor`。
- **`mlir/include/mlir/Interfaces/SideEffectInterfaces.td`**：`MemoryEffects`、`NoMemoryEffect`、`Pure`。解释「trait 携带 interface」的最重要例子。
- **`mlir/include/mlir/Interfaces/DestinationStyleOpInterface.td`**：DPS 契约与 verifier。qtx 不选 DPS 的直接依据。
- **[LLVM Programmer's Manual: isa/cast/dyn_cast](https://llvm.org/docs/ProgrammersManual.html#the-isa-cast-and-dyn-cast-templates)**：解释为什么接口上的 `cast` 在 NDEBUG 下会静默返回空 concept。

→ 下一章：[Ch 13 — 方言注册、依赖、extension 与插件](./13-dialect-registration.md)
