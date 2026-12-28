# -*- coding: utf-8 -*-

from matplotlib import pyplot as plt
# import numpy as np

# from ase.data import atomic_numbers
# from samos.utils.colors import get_color
from copy import deepcopy


_QUANTITIES = {
    'rdf': dict(key='rdf', name='RDF', symbol='g(r)', ylabel=r'$g(r)$'),
    'pairdens': dict(
        key='pairdens', name='pair density', symbol=r'\rho(r)',
        ylabel=r'$\rho(r)$ $\left(\mathrm{\AA}^{-3}\right)$'),
}


def _quantity(rdf_res, species_pairs):
    """
    The entry in :data:`_QUANTITIES` of what to draw.

    An isolated system has no volume, so
    :meth:`~samos.analysis.rdf.RDF.run` reports the pair density and no
    g(r).  One choice is made for the whole figure, so the axis label
    and the lines cannot name different quantities.
    """
    names = rdf_res.get_arraynames()
    for spec1, spec2 in species_pairs:
        if 'rdf_{}_{}'.format(spec1, spec2) in names:
            return _QUANTITIES['rdf']
    return _QUANTITIES['pairdens']


def plot_rdf(
        rdf_res,
        ax=None, ax2=None,  # no_legend=False, species_of_interest=None,
        show=False,  # label=None,
        no_label=False,
        # alpha_fill=0.2, alpha_block=0.3, alpha_fit=0.4,
        # color_scheme='jmol', exclude_from_label=None,
        plot_params={}, plot_params2={}, no_int=False,
        **kwargs):

    if ax is None:
        fig = plt.figure(**kwargs)
        ax = fig.add_subplot(1, 1, 1)

    if not (no_int) and ax2 is None:
        ax2 = ax.twinx()

    attrs = rdf_res.get_attrs()
    quantity = _quantity(rdf_res, attrs['species_pairs'])

    handles = []
    for spec1, spec2 in attrs['species_pairs']:
        try:
            values = rdf_res.get_array('{}_{}_{}'.format(
                quantity['key'], spec1, spec2))
        except KeyError:
            print(
                'Warning: {} for {}-{} was not calculated, skipping'
                ''.format(quantity['name'], spec1, spec2))
            continue
        integral = rdf_res.get_array('int_{}_{}'.format(spec1, spec2))
        radii = rdf_res.get_array('radii_{}_{}'.format(spec1, spec2))
        plot_params_ = deepcopy(plot_params)
        plot_params2_ = deepcopy(plot_params2)

        if 'color' in plot_params_:
            pass
        elif 'colordict' in plot_params_:
            plot_params_['color'] = plot_params_.pop(
                'colordict')['{}_{}'.format(spec1, spec2)]
        if 'label' not in plot_params_ and not no_label:
            if 'labelspec' in plot_params_:
                labelspec = plot_params_.pop('labelspec')
                plot_params_['label'] = r'${}_{{{}-{}}}$ {}'.format(
                    quantity['symbol'], spec1, spec2, labelspec)
            else:
                plot_params_['label'] = r'{}-{}'.format(spec1, spec2)
        if 'label' not in plot_params2_ and not no_label:
            plot_params2_['label'] = r'$\int g(r)$ {} {}'.format(spec1, spec2)
        l, = ax.plot(radii, values, **plot_params_)
        handles.append(l)
        if 'color' in plot_params2_:
            pass
        elif 'colordict' in plot_params2_:
            plot_params2_['color'] = plot_params2_.pop(
                'colordict')['{}_{}'.format(spec1, spec2)]
        else:
            plot_params2_['color'] = l.get_color()
        if not (no_int):
            l2, = ax2.plot(radii, integral, '--', **plot_params2_)
            handles.append(l2)

    ax.set_xlabel(r'$r$ $\left(\mathrm{\AA}\right)$')
    ax.set_ylabel(quantity['ylabel'])
    ax.legend(loc=2, handlelength=1.0)
    if not (no_int):
        ax2.set_ylabel(r'$\int \rho(r) \mathrm{d}r$')
    if show:
        plt.show()
    return handles


def plot_adf(adf_res, ax=None, show=False, no_label=False,
             plot_params={}, **kwargs):
    """
    Plot the angular distribution functions in *adf_res*.

    :param adf_res:
        The AttributedArray returned by
        :meth:`~samos.analysis.rdf.ADF.run`.
    :param ax: The axes to draw into, a new figure is made if None
    :param bool show: Whether to call plt.show() at the end
    :param bool no_label: Suppress the legend labels
    :param dict plot_params: Passed on to ax.plot for every triplet
    :returns: The list of line handles, one per plotted triplet
    """
    if ax is None:
        fig = plt.figure(**kwargs)
        ax = fig.add_subplot(1, 1, 1)

    handles = []
    for sl, sc, sr in adf_res.get_attr('species_triplets'):
        key = '{}_{}_{}'.format(sl, sc, sr)
        if 'adf_{}'.format(key) not in adf_res:
            # a triplet whose centre species is absent is not computed
            continue
        params = deepcopy(plot_params)
        if 'label' not in params and not no_label:
            params['label'] = '{}-{}-{}'.format(sl, sc, sr)
        l, = ax.plot(adf_res.get_array('angles_{}'.format(key)),
                     adf_res.get_array('adf_{}'.format(key)), **params)
        handles.append(l)

    ax.set_xlabel(r'angle $\left(\mathrm{deg}\right)$')
    ax.set_ylabel('ADF (per center atom per frame per deg)')
    if not no_label:
        ax.legend()
    if show:
        plt.show()
    return handles
