"""Numerical guards for the KNL3 offline predictor."""
import unittest
import numpy as np
import torch
from fit import Network, blob, final_layer, quantize


class Parameters(unittest.TestCase):
    def test_round_before_check_without_narrowing(self):
        x=np.array([0.49,-0.5,-1.5,32765.,*([0.]*12)])
        w,b=final_layer(np.stack([x,-x]),np.array([1e9,-1e9]))
        np.testing.assert_array_equal(w,np.rint([x,-x]))
        np.testing.assert_array_equal(b,[1e9,-1e9])

    def test_rescale_extremes_per_output(self):
        w=np.full((2,16),-float(2**31))
        w[1]=0.5
        weights,bias=final_layer(w,np.array([-float(2**31),4.0]))
        self.assertTrue(np.all(np.abs(weights).sum(axis=1)<=32767))
        self.assertTrue(np.all(np.abs(bias)<=1e9))
        self.assertTrue(np.all(weights[0]<0))
        self.assertEqual(bias[1],4.)
        _,bias=final_layer(np.zeros_like(w),np.array([float(2**31),-float(2**31)]))
        np.testing.assert_array_equal(bias,[1e9,-1e9])

    def test_nonfinite_or_outside_integer_range(self):
        for value in (np.nan,np.inf,-np.inf,2**31,-2**31-1):
            with self.assertRaises(ValueError):
                blob([value],"<i4")
        for value in (np.nan,np.inf,-np.inf):
            with self.assertRaises(ValueError):
                final_layer(np.zeros((2,16)),np.array([value,0.]))

    def test_extreme_hidden_and_final_layers_are_representable(self):
        net=Network(57)
        with torch.no_grad():
            net.fc1.bias.fill_(1e8)
            net.fc2.weight.fill_(-1e9)
            net.fc2.bias.fill_(1e9)
        data=quantize(net,torch.zeros((1,57)),25)
        self.assertEqual(len(data),1336)
        self.assertTrue(np.all(np.abs(np.frombuffer(data[-136:-72],"<i4").astype("i8"))<=2e9))
        w=np.frombuffer(data[-72:-8],"<i2").astype("i8").reshape(2,16)
        self.assertTrue(np.all(np.abs(w).sum(axis=1)<=32767))
        self.assertTrue(np.all(np.abs(np.frombuffer(data[-8:],"<i4").astype("i8"))<=1e9))


if __name__=="__main__":
    unittest.main()
