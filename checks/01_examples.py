"""Example 1 (six tokens) and the Prouhet-Thue-Morse family of Appendix E.

Example 1: logits ln x for x in {1,2,3,5,6,7}, A = {1,5,6}, B = {2,3,7}.
The label scores sum_A x^beta and sum_B x^beta tie at beta = 1 and 2
(T = 1 and 1/2), and the winner goes B -> A -> B from hot to cold.
Appendix E: sign F(beta) must equal sign[beta (beta-1) ... (beta-m+1)].
"""
A, B = [1, 5, 6], [2, 3, 7]
print("Example 1: A={1,5,6}, B={2,3,7}, logits ln x")
for b in [0.5, 1, 1.5, 2, 3]:
    sa, sb = sum(k**b for k in A), sum(k**b for k in B)
    print(f"  beta={b:<4} T={1/b:.3f}  A={sa:9.3f}  B={sb:9.3f}  winner={'A' if sa>sb+1e-9 else 'B' if sb>sa+1e-9 else 'tie'}")

print("\nAppendix E: sign F(beta) should equal sign[beta(beta-1)...(beta-m+1)]")
for m in [3, 4, 5]:
    A = [k+1 for k in range(2**m) if bin(k).count('1') % 2 == m % 2]
    B = [k+1 for k in range(2**m) if bin(k).count('1') % 2 != m % 2]
    ok = True
    for b in [x + 0.5 for x in range(m + 1)]:
        F = sum(a**b for a in A) - sum(c**b for c in B)
        prod = 1.0
        for j in range(m): prod *= (b - j)
        ok &= (F > 0) == (prod > 0)
    print(f"  m={m}: A={A}  sign check {'OK' if ok else 'FAIL'}")
