@testset "VariationEmitter" begin
    emitter = VariationEmitter(GaussianMutation(0.1); batch_size=7)
    @test QD.batch_size(emitter) == 7
    @test_throws "batch_size must be at least 1, got 0" VariationEmitter(GaussianMutation(0.1); batch_size=0)

    archive = GridArchive((4,), ((0, 1),))
    @test_throws "empty archive" QD.ask(Xoshiro(1), emitter, archive)
    QD.add!(archive, [0.0, 0.0], Evaluation(0.0, SVector(0.1)))
    xs = QD.ask(Xoshiro(1), emitter, archive)
    @test xs isa Vector{Vector{Float64}}
    @test length(xs) == 7
    @test all(x -> x != [0.0, 0.0], xs)
    @test QD.ask(Xoshiro(1), emitter, archive) == xs
end

@testset "VariationEmitter with a crossover" begin
    # An archive with two elites, [0,0,0] and [1,1,1]. Without isotropic noise a
    # child lies on the line through its two parents, so all entries are equal.
    archive = GridArchive((4,), ((0, 1),))
    QD.add!(archive, [0.0, 0.0, 0.0], Evaluation(0.0, SVector(0.1)))
    QD.add!(archive, [1.0, 1.0, 1.0], Evaluation(0.0, SVector(0.9)))

    emitter = VariationEmitter(IsoLineVariation(0.0, 1.0); batch_size=400)
    xs = QD.ask(Xoshiro(1), emitter, archive)
    @test xs isa Vector{Vector{Float64}}
    @test length(xs) == 400
    @test all(x -> x[1] == x[2] == x[3], xs)
    # parents differ in about half of the pairs, so many children leave {0, 1}
    @test count(x -> x[1] != 0 && x[1] != 1, xs) > 100
    @test QD.ask(Xoshiro(1), emitter, archive) == xs

    # with no noise at all every child is a copy of its first parent
    copies = QD.ask(Xoshiro(1), VariationEmitter(IsoLineVariation(0.0, 0.0); batch_size=50), archive)
    @test all(x -> x == [0.0, 0.0, 0.0] || x == [1.0, 1.0, 1.0], copies)
    @test any(==([0.0, 0.0, 0.0]), copies) && any(==([1.0, 1.0, 1.0]), copies)

    # a single elite is both parents
    single = GridArchive((4,), ((0, 1),))
    QD.add!(single, [2.0, 3.0], Evaluation(0.0, SVector(0.1)))
    @test all(==([2.0, 3.0]), QD.ask(Xoshiro(1), VariationEmitter(IsoLineVariation(0.0, 5.0); batch_size=10), single))
end

# A mutation that waits before it returns, and records how many of its calls are under
# way at once.
struct WaitingMutation <: AbstractVariation
    seconds::Float64
    running::Threads.Atomic{Int}
    most::Threads.Atomic{Int}
end

WaitingMutation(seconds) = WaitingMutation(seconds, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))

function QD.vary(rng, op::WaitingMutation, parent)
    Threads.atomic_max!(op.most, Threads.atomic_add!(op.running, 1) + 1)
    sleep(op.seconds)
    Threads.atomic_sub!(op.running, 1)
    return parent .+ randn(rng, length(parent))
end

struct FailingMutation <: AbstractVariation end

QD.vary(rng, ::FailingMutation, parent) = throw(ArgumentError("cannot vary this parent"))

@testset "ParallelVariationEmitter" begin
    emitter = ParallelVariationEmitter(GaussianMutation(0.1); batch_size=7)
    @test QD.batch_size(emitter) == 7
    @test_throws "batch_size must be at least 1, got 0" ParallelVariationEmitter(GaussianMutation(0.1); batch_size=0)

    archive = GridArchive((4,), ((0, 1),))
    @test_throws "empty archive" QD.ask(Xoshiro(1), emitter, archive)
    for (i, d) in enumerate((0.1, 0.4, 0.9))
        QD.add!(archive, fill(Float64(i), 3), Evaluation(0.0, SVector(d)))
    end
    xs = QD.ask(Xoshiro(1), emitter, archive)
    @test xs isa Vector{Vector{Float64}}
    @test length(xs) == 7
    @test QD.ask(Xoshiro(1), emitter, archive) == xs

    # the parents first, then one seed per child, all from the run's generator
    rng = Xoshiro(1)
    parents = QD.sample_elites(rng, archive, 7)
    seeds = [rand(rng, UInt64) for _ in 1:7]
    @test xs == [QD.vary(Xoshiro(seeds[i]), emitter.op, parents[i]) for i in 1:7]

    crossover = ParallelVariationEmitter(IsoLineVariation(0.05, 0.3); batch_size=9)
    rng = Xoshiro(2)
    first_parents = QD.sample_elites(rng, archive, 9)
    second_parents = QD.sample_elites(rng, archive, 9)
    seeds = [rand(rng, UInt64) for _ in 1:9]
    @test QD.ask(Xoshiro(2), crossover, archive) ==
          [QD.vary(Xoshiro(seeds[i]), crossover.op, first_parents[i], second_parents[i]) for i in 1:9]

    # every child is under way at once, also on one thread
    waiting = WaitingMutation(0.2)
    @test length(QD.ask(Xoshiro(1), ParallelVariationEmitter(waiting; batch_size=12), archive)) == 12
    @test waiting.most[] == 12
    @test waiting.running[] == 0

    @test_throws "cannot vary this parent" QD.ask(Xoshiro(1), ParallelVariationEmitter(FailingMutation(); batch_size=4),
                                                  archive)

    prob = Rastrigin(3)
    alg = QDAlgorithm(GridArchive(prob; dims=(5, 5)), (ParallelVariationEmitter(GaussianMutation(0.2); batch_size=10),))
    result = solve(prob, alg; budget=300, rng=Xoshiro(3))
    @test solve(prob, alg; budget=300, rng=Xoshiro(3)).history == result.history
    @test collect(QD.elites(result.archive)) == collect(QD.elites(solve(prob, alg; budget=300, rng=Xoshiro(3)).archive))
end

@testset "emitter keyword of the algorithm constructors" begin
    prob = Rastrigin(3)
    op = IsoLineVariation(0.01, 0.1)
    @test only(MAPElites(prob; dims=(5, 5)).emitters) isa VariationEmitter
    alg = MAPElites(prob; dims=(5, 5), batch_size=12, variation=op, emitter=ParallelVariationEmitter)
    @test only(alg.emitters) isa ParallelVariationEmitter{typeof(op)}
    @test QD.batch_size(only(alg.emitters)) == 12
    @test alg.archive isa GridArchive
    @test only(MAPElites(GridArchive(prob; dims=(5, 5)); emitter=ParallelVariationEmitter).emitters) isa
          ParallelVariationEmitter

    bi = BiSphere(3)
    @test only(MOME(bi; dims=(4, 4)).emitters) isa VariationEmitter
    mome = MOME(bi; dims=(4, 4), emitter=ParallelVariationEmitter)
    @test only(mome.emitters) isa ParallelVariationEmitter
    @test length(solve(bi, mome; budget=200, rng=Xoshiro(1)).archive) > 0
    @test only(MOME(mome.archive; emitter=ParallelVariationEmitter).emitters) isa ParallelVariationEmitter

    noisy = StochasticQDProblem((rng, x) -> (-sum(abs2, x), (x[1], x[2]) .+ 0.05 .* randn(rng, 2));
                                init=rng -> randn(rng, 3), bounds=((-3, 3), (-3, 3)))
    spread = SampledSpread(noisy; n_samples=3)
    @test only(MELS(spread; dims=(4, 4)).emitters) isa VariationEmitter
    mels = MELS(spread; dims=(4, 4), emitter=ParallelVariationEmitter)
    @test only(mels.emitters) isa ParallelVariationEmitter
    @test length(solve(spread, mels; budget=300, rng=Xoshiro(1)).archive) > 0
    @test only(MELS(mels.archive; emitter=ParallelVariationEmitter).emitters) isa ParallelVariationEmitter
end

# A variation that holds an object it uses, as one that holds a process or a connection
# would, and counts the children it makes.
struct CountingMutation <: AbstractVariation
    calls::Base.RefValue{Int}
end
function QD.vary(rng, op::CountingMutation, parent)
    op.calls[] += 1
    return parent .+ 0.1 .* randn(rng, length(parent))
end

# An emitter with state that defines no `init_state`.
mutable struct ForgetfulEmitter <: AbstractEmitter
    rounds::Int
end
QD.batch_size(::ForgetfulEmitter) = 4
QD.ask(rng, e::ForgetfulEmitter, archive::AbstractArchive{G}) where {G} = QD.sample_elites(rng, archive, 4)

@testset "emitter states" begin
    prob = QDProblem(x -> (-sum(abs2, x), (x[1], x[2])); init=rng -> randn(rng, 3), bounds=((-3, 3), (-3, 3)))
    archive = GridArchive(prob; dims=(5, 5), outside=ClampOutside())
    # an emitter without state is its own state
    emitter = VariationEmitter(GaussianMutation(0.1); batch_size=4)
    @test QD.init_state(Xoshiro(1), emitter, archive) === emitter

    # a run uses the variation of the emitter, not a copy of it
    op = CountingMutation(Ref(0))
    alg = QDAlgorithm(archive, (VariationEmitter(op; batch_size=10),))
    state = init(prob, alg; budget=100, rng=Xoshiro(1))
    @test only(state.emitters).op === op
    solve!(state)
    @test op.calls[] == 90                                  # every child after the initial ten
    solve(prob, alg; budget=100, rng=Xoshiro(1))
    @test op.calls[] == 180

    # a mutable emitter needs init_state, or a run would change the next one
    @test_throws "ForgetfulEmitter is a mutable struct, so a run that changed it would change the next run too; define QualityDiversity.init_state(rng, emitter::ForgetfulEmitter, archive)" init(prob, QDAlgorithm(archive, (ForgetfulEmitter(0),)); budget=100, rng=Xoshiro(1))
end
