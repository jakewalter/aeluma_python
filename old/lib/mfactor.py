def mfactor(N):
    if not isinstance(N, int):
        print('ERROR mfactor: input must be a scalar integer')
        return []

    vfact = []
    nloop = int(N**0.5) + 1  # Adding 1 to include the square root if it's an integer

    for jfact in range(1, nloop):
        if N % jfact == 0:  # it is an integer
            vfact.append(jfact)
            if jfact != N // jfact:
                vfact.append(N // jfact)

    vfact.sort()
    return vfact
