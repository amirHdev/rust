use std::hash::Hash;
use std::intrinsics;
use std::marker::DiscriminantKind;

use rustc_data_structures::fx::FxHashMap;
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_span::{SpanDecoder, SpanEncoder};

use crate::inherent::*;
use crate::predicates::{Clause, Predicate};
use crate::visit::TypeVisitable;
use crate::{
    self as ty, Const, ConstKind, Interner, PredicateKind, Region, RegionKind, UnsafeBinderInner,
};

/// A decoder that can reconstruct interned type IR values by supplying the
/// interner that owns the decoded data.
///
/// Some serialized type IR wrappers only store their structural kind. When
/// decoding, those kinds have to be re-interned instead of rebuilt as raw
/// values, so their `Decodable` impls need access to the active interner in
/// addition to the byte stream.
pub trait InternerDecoder: Decoder {
    type Interner: Interner;

    fn interner(&self) -> Self::Interner;
}

/// The shorthand encoding uses an enum's variant index `usize`
/// and is offset by this value so it never matches a real variant.
/// This offset is also chosen so that the first byte is never < 0x80.
pub const SHORTHAND_OFFSET: usize = 0x80;

pub trait TyEncoder<I: Interner>: SpanEncoder {
    const CLEAR_CROSS_CRATE: bool;

    fn position(&self) -> usize;

    fn type_shorthands(&mut self) -> &mut FxHashMap<I::Ty, usize>;

    fn predicate_shorthands(&mut self) -> &mut FxHashMap<PredicateKind<I>, usize>;

    fn encode_alloc_id(&mut self, alloc_id: &I::AllocId);
}

pub trait TyDecoder<I: Interner>: SpanDecoder + InternerDecoder<Interner = I> {
    const CLEAR_CROSS_CRATE: bool;

    fn cached_ty_for_shorthand<F>(&mut self, shorthand: usize, or_insert_with: F) -> I::Ty
    where
        F: FnOnce(&mut Self) -> I::Ty;

    fn with_position<F, R>(&mut self, pos: usize, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R;

    fn positioned_at_shorthand(&self) -> bool {
        (self.peek_byte() & (SHORTHAND_OFFSET as u8)) != 0
    }

    fn decode_alloc_id(&mut self) -> I::AllocId;
}

pub trait EncodableWithShorthand<I: Interner, E: TyEncoder<I>>: Copy + Eq + Hash {
    type Variant: Encodable<E>;
    fn variant(&self) -> Self::Variant;
}

impl<I: Interner, E: TyEncoder<I>> EncodableWithShorthand<I, E> for PredicateKind<I>
where
    PredicateKind<I>: Encodable<E>,
{
    type Variant = PredicateKind<I>;

    #[inline]
    fn variant(&self) -> Self::Variant {
        *self
    }
}

/// Encode the given value or a previously cached shorthand.
pub(crate) fn encode_with_shorthand<I: Interner, E, T, M>(encoder: &mut E, value: &T, cache: M)
where
    E: TyEncoder<I>,
    M: for<'b> Fn(&'b mut E) -> &'b mut FxHashMap<T, usize>,
    T: EncodableWithShorthand<I, E>,
    // The discriminant and shorthand must have the same size.
    T::Variant: DiscriminantKind<Discriminant = isize>,
{
    let existing_shorthand = cache(encoder).get(value).copied();
    if let Some(shorthand) = existing_shorthand {
        encoder.emit_usize(shorthand);
        return;
    }

    let variant = value.variant();

    let start = encoder.position();
    variant.encode(encoder);
    let len = encoder.position() - start;

    // The shorthand encoding uses the same usize as the
    // discriminant, with an offset so they can't conflict.
    let discriminant = intrinsics::discriminant_value(&variant);
    assert!(SHORTHAND_OFFSET > discriminant as usize);

    let shorthand = start + SHORTHAND_OFFSET;

    // Get the number of bits that leb128 could fit
    // in the same space as the fully encoded type.
    let leb128_bits = len * 7;

    // Check that the shorthand is a not longer than the
    // full encoding itself, i.e., it's an obvious win.
    if leb128_bits >= 64 || (shorthand as u64) < (1 << leb128_bits) {
        cache(encoder).insert(*value, shorthand);
    }
}

macro_rules! impl_binder_encode_decode {
    ($($t:ty),+ $(,)?) => {
        $(
            impl<I: Interner, E: rustc_serialize::Encoder> rustc_serialize::Encodable<E> for ty::Binder<I, $t>
            where
                $t: rustc_serialize::Encodable<E>,
                I::BoundVarKinds: rustc_serialize::Encodable<E>,
            {
                fn encode(&self, e: &mut E) {
                    self.bound_vars().encode(e);
                    self.as_ref().skip_binder().encode(e);
                }
            }
            impl<I: Interner, D: rustc_serialize::Decoder> rustc_serialize::Decodable<D> for ty::Binder<I, $t>
            where
                $t: TypeVisitable<I> + rustc_serialize::Decodable<D>,
                I::BoundVarKinds: rustc_serialize::Decodable<D>,
            {
                fn decode(decoder: &mut D) -> Self {
                    let bound_vars = rustc_serialize::Decodable::decode(decoder);
                    ty::Binder::bind_with_vars(rustc_serialize::Decodable::decode(decoder), bound_vars)
                }
            }
        )*
    }
}

impl_binder_encode_decode! {
    ty::FnSig<I>,
    ty::FnSigTys<I>,
    ty::TraitClause<I>,
    ty::ExistentialPredicate<I>,
    ty::TraitRef<I>,
    ty::ExistentialTraitRef<I>,
    ty::HostEffectClause<I>,
}

impl<T: GenericArgs<I>, I: Interner<GenericArgs = T>, E: Encoder> Encodable<E> for ty::Binder<I, T>
where
    T: Encodable<E>,
    I::BoundVarKinds: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.bound_vars().encode(e);
        self.as_ref().skip_binder().encode(e);
    }
}

impl<T: GenericArgs<I>, I: Interner<GenericArgs = T>, D: Decoder> Decodable<D> for ty::Binder<I, T>
where
    T: TypeVisitable<I> + Decodable<D>,
    I::BoundVarKinds: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        let bound_vars = Decodable::decode(decoder);
        ty::Binder::bind_with_vars(Decodable::decode(decoder), bound_vars)
    }
}

impl<I: Interner, E: Encoder> Encodable<E> for UnsafeBinderInner<I>
where
    I::Ty: Encodable<E>,
    I::BoundVarKinds: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.bound_vars().encode(e);
        self.as_ref().skip_binder().encode(e);
    }
}

impl<I: Interner, D: Decoder> Decodable<D> for UnsafeBinderInner<I>
where
    I::Ty: TypeVisitable<I> + Decodable<D>,
    I::BoundVarKinds: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        let bound_vars = Decodable::decode(decoder);
        ty::Binder::bind_with_vars(Decodable::decode(decoder), bound_vars).into()
    }
}

impl<I: Interner, E: Encoder> Encodable<E> for Region<I>
where
    RegionKind<I>: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.kind().encode(e);
    }
}

// Decoding a region needs an interner so it can decode a RegionKind and
// re-intern it.
impl<I: Interner, D: InternerDecoder<Interner = I>> Decodable<D> for Region<I>
where
    RegionKind<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        decoder.interner().intern_region(Decodable::decode(decoder))
    }
}

impl<I: Interner, E: Encoder> Encodable<E> for Const<I>
where
    ConstKind<I>: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.kind().encode(e);
    }
}

impl<I: Interner, D: InternerDecoder<Interner = I>> Decodable<D> for Const<I>
where
    ConstKind<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        Const::new(decoder.interner(), Decodable::decode(decoder))
    }
}

impl<I: Interner, E: TyEncoder<I>> Encodable<E> for Predicate<I>
where
    I::BoundVarKinds: Encodable<E>,
    PredicateKind<I>: Encodable<E>,
{
    fn encode(&self, encoder: &mut E) {
        let kind = self.kind();
        kind.bound_vars().encode(encoder);
        I::encode_with_shorthand(encoder, &kind.skip_binder(), TyEncoder::<I>::predicate_shorthands);
    }
}

impl<I: Interner, D: TyDecoder<I>> Decodable<D> for Predicate<I>
where
    I::BoundVarKinds: Decodable<D>,
    PredicateKind<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        let bound_vars = Decodable::decode(decoder);
        let kind = ty::Binder::bind_with_vars(
            if decoder.positioned_at_shorthand() {
                let pos = decoder.read_usize();
                assert!(pos >= SHORTHAND_OFFSET);
                let shorthand = pos - SHORTHAND_OFFSET;
                decoder.with_position(shorthand, PredicateKind::<I>::decode)
            } else {
                PredicateKind::<I>::decode(decoder)
            },
            bound_vars,
        );
        Self::new(decoder.interner(), kind)
    }
}

impl<I: Interner, E: TyEncoder<I>> Encodable<E> for Clause<I>
where
    Predicate<I>: Encodable<E>,
{
    fn encode(&self, encoder: &mut E) {
        self.as_predicate().encode(encoder);
    }
}

impl<I: Interner, D: TyDecoder<I>> Decodable<D> for Clause<I>
where
    Predicate<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        Predicate::decode(decoder).expect_clause()
    }
}
